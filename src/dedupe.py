"""Variant detection for newly-generated ideas.

Hybrid match strategy:
  1. Embed the new idea's (name + one_liner + problem) text.
  2. Query match_ideas() for the top-5 nearest canonicals in the same
     sector within the last 60 days.
  3. If no candidates returned → it's novel, return None.
  4. Otherwise, send the candidates + the new idea to a small LLM judge
     prompt. The LLM returns either a canonical id (with reason) or null.
  5. Validate the returned id is one of the candidates — drop hallucinations.

Soft-fail throughout: any error path returns None, which means the new
idea is inserted as a canonical. Worse case: a genuine variant slips
through as a duplicate canonical, no data corruption.
"""
from __future__ import annotations

import json
from typing import Any

from .embeddings import compose_idea_text, embed_text
from .llm import chat_json
from .storage import _get_client

LOOKBACK_DAYS = 60
MATCH_COUNT = 5

JUDGE_SYSTEM = """You decide whether a newly-generated startup idea is a near-duplicate of an existing one.

You will receive:
  - candidate ideas (1-5 existing canonical ideas in the same sector, each with id, name, one_liner, problem)
  - a new idea (name, one_liner, problem, target_customer, solution)

Two ideas should be considered the same when they target the SAME underlying problem for the SAME class of customer with a SOLUTION that's mechanically equivalent — even if the framing, name, or specific tooling differs.

Two ideas should be considered DIFFERENT when:
  - they target different ICPs (e.g. enterprise vs. SMB),
  - they tackle different mechanisms (e.g. detection vs. prevention vs. remediation),
  - one is a horizontal platform and the other is a vertical app for a single use case,
  - or the why-now is structurally different.

Be conservative. When in doubt, classify as different — false-positive merging destroys distinct ideas; false-negative merging just creates one extra duplicate that we can prune later.

You MUST respond with ONLY a valid JSON object — no prose before or after, no code fences.

Output schema (when the new idea matches one of the candidates):

{
  "canonical_id": "<uuid of the matching candidate>",
  "reason": "<one sentence explaining the overlap>"
}

If the new idea is genuinely novel (or matches none of the candidates with high confidence):

{
  "canonical_id": null,
  "reason": "<one sentence explaining the distinction>"
}
"""


def _is_uuid(s: str) -> bool:
    if not isinstance(s, str) or len(s) != 36:
        return False
    return s.count("-") == 4


def find_canonical(idea: dict[str, Any], sector: str) -> tuple[str | None, list[float] | None]:
    """Decide whether `idea` is a variant of an existing canonical in `sector`.

    Returns (canonical_id_or_none, embedding_or_none). The embedding is
    surfaced so the caller can persist it on the new row regardless of
    variant outcome — every idea (canonical or variant) gets an embedding.

    Soft-fail: any error in the embedding or LLM step returns (None, None)
    and the caller inserts the idea as a canonical with no embedding. The
    backfill workflow can fill in the embedding later.
    """
    text = compose_idea_text(idea)
    if not text:
        return None, None

    try:
        embedding = embed_text(text)
    except Exception as e:  # noqa: BLE001
        print(f"  ! dedupe: embedding failed: {e}")
        return None, None

    client = _get_client()
    try:
        resp = client.rpc(
            "match_ideas",
            {
                "query_embedding": embedding,
                "match_sector": sector,
                "lookback_days": LOOKBACK_DAYS,
                "match_count": MATCH_COUNT,
            },
        ).execute()
    except Exception as e:  # noqa: BLE001
        print(f"  ! dedupe: match_ideas RPC failed: {e}")
        return None, embedding

    candidates = resp.data or []
    if not candidates:
        return None, embedding

    candidate_payload = [
        {
            "id": c["id"],
            "name": c.get("name", ""),
            "one_liner": c.get("one_liner") or "",
            "problem": c.get("problem") or "",
            "similarity": c.get("similarity"),
        }
        for c in candidates
    ]
    new_payload = {
        "name": idea.get("name", ""),
        "one_liner": idea.get("one_liner") or "",
        "problem": idea.get("problem") or "",
        "target_customer": idea.get("target_customer") or "",
        "solution": idea.get("solution") or "",
    }
    user_message = (
        "Decide whether the new idea is a duplicate of any candidate. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(
            {"candidates": candidate_payload, "new_idea": new_payload},
            indent=2,
        )
    )

    judge = chat_json("cluster", JUDGE_SYSTEM, user_message, max_tokens=500)
    if judge is None:
        return None, embedding

    canonical_id = judge.get("canonical_id")
    if canonical_id is None:
        return None, embedding
    if not _is_uuid(canonical_id):
        print(f"  ! dedupe: judge returned non-uuid: {canonical_id!r}")
        return None, embedding

    valid_ids = {c["id"] for c in candidates}
    if canonical_id not in valid_ids:
        # Hallucinated id (or one outside the candidate pool). Drop it.
        print(f"  ! dedupe: judge returned id not in candidate set: {canonical_id}")
        return None, embedding

    # Resolve through chain defensively. match_ideas already filters to
    # canonical_idea_id IS NULL, but if the schema invariant is ever
    # violated we don't want a variant pointing at another variant.
    try:
        resolved = (
            client.table("ideas")
            .select("id, canonical_idea_id")
            .eq("id", canonical_id)
            .single()
            .execute()
        )
        row = resolved.data
        if row and row.get("canonical_idea_id"):
            return row["canonical_idea_id"], embedding
    except Exception as e:  # noqa: BLE001
        print(f"  ! dedupe: chain resolution failed: {e}")
        # Fall through and use the matched id directly.

    return canonical_id, embedding
