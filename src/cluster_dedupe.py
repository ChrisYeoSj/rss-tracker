"""Variant detection for newly-formed clusters.

Sibling of dedupe.py — same hybrid match strategy applied one layer up.
For each cluster the cluster_problems stage produces this run, embed
(theme + description), find the top-5 nearest canonical clusters in the
same sector within the last 60 days, then ask the LLM whether the new
cluster is the same theme as any candidate.

Conservatism is the design goal: false-positive merging silently kills
distinct themes; false-negative merging just lets one extra duplicate
exist. The prompt biases hard toward "different".

When a match is found, main.py treats the new cluster as a variant —
inserts it with canonical_cluster_id set, skips the ideate stage for
that cluster (the canonical's ideas already cover this theme).
"""
from __future__ import annotations

import json
from typing import Any

from .embeddings import embed_text
from .llm import chat_json
from .storage import _get_client

LOOKBACK_DAYS = 60
MATCH_COUNT = 5

JUDGE_SYSTEM = """You decide whether a newly-formed cluster of problems is the same THEME as an existing cluster.

You will receive:
  - candidates: 1-5 existing canonical clusters in the same sector, each with id, theme, description, recurrence_count, severity_avg
  - new cluster: theme, description

Two clusters are the same THEME when they describe the same underlying mechanism, the same affected population, or the same failing system — even if the words and emphasis differ. "Counter-UAS gaps in contested airspace" and "Drone defeat in active combat zones" are the same theme. "Healthcare insurer margin compression from GLP-1s" and "Pharma pricing pressure on weight-loss drugs" are NOT — same domain, different mechanism (insurer vs. manufacturer).

Two clusters are DIFFERENT when:
  - they target different ICPs (consumer vs. enterprise, federal vs. local),
  - the failing mechanism differs (detection vs. prevention vs. remediation),
  - one is a horizontal pattern and the other is a vertical instance,
  - the why-now is structurally different.

Be CONSERVATIVE. When in doubt, classify as different — false-positive merging destroys distinct themes; false-negative merging just creates one extra duplicate that we can prune later.

You MUST respond with ONLY a valid JSON object — no prose, no code fences.

Output schema (when the new cluster matches one of the candidates):

{
  "canonical_id": "<uuid of the matching candidate>",
  "reason": "<one sentence explaining the overlap>"
}

If the new cluster is genuinely novel (or matches none of the candidates with high confidence):

{
  "canonical_id": null,
  "reason": "<one sentence explaining the distinction>"
}
"""


def _is_uuid(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 36 and s.count("-") == 4


def _compose_cluster_text(theme: str, description: str | None) -> str:
    """Project a cluster to the text we embed. Theme is mandatory; description
    adds context about the mechanism.
    """
    parts = [theme.strip(), (description or "").strip()]
    return ". ".join(p for p in parts if p)


def find_canonical_cluster(
    theme: str,
    description: str | None,
    sector: str,
) -> tuple[str | None, list[float] | None]:
    """Decide whether the new cluster is a variant of an existing canonical.

    Returns (canonical_id_or_none, embedding_or_none). The embedding is
    surfaced so the caller can persist it on the new row regardless of
    variant outcome — every cluster (canonical or variant) gets an
    embedding to keep the candidate pool searchable.

    Soft-fail: any error in the embedding or LLM step returns
    (None, embedding_so_far_or_none) and the caller inserts the cluster
    as a canonical. The cluster embedding backfill workflow can fill in a
    missing embedding later.
    """
    text = _compose_cluster_text(theme, description)
    if not text:
        return None, None

    try:
        embedding = embed_text(text)
    except Exception as e:  # noqa: BLE001
        print(f"  ! cluster dedupe: embedding failed: {e}")
        return None, None

    client = _get_client()
    try:
        resp = client.rpc(
            "match_clusters",
            {
                "query_embedding": embedding,
                "match_sector": sector,
                "lookback_days": LOOKBACK_DAYS,
                "match_count": MATCH_COUNT,
            },
        ).execute()
    except Exception as e:  # noqa: BLE001
        print(f"  ! cluster dedupe: match_clusters RPC failed: {e}")
        return None, embedding

    candidates = resp.data or []
    if not candidates:
        return None, embedding

    candidate_payload = [
        {
            "id": c["id"],
            "theme": c.get("theme", ""),
            "description": c.get("description") or "",
            "recurrence_count": c.get("recurrence_count"),
            "severity_avg": c.get("severity_avg"),
            "similarity": c.get("similarity"),
        }
        for c in candidates
    ]
    new_payload = {"theme": theme, "description": description or ""}

    user_message = (
        "Decide whether the new cluster is the same theme as any candidate. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(
            {"candidates": candidate_payload, "new_cluster": new_payload},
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
        print(f"  ! cluster dedupe: judge returned non-uuid: {canonical_id!r}")
        return None, embedding

    valid_ids = {c["id"] for c in candidates}
    if canonical_id not in valid_ids:
        print(f"  ! cluster dedupe: judge returned id not in candidate set: {canonical_id}")
        return None, embedding

    # Resolve through chain defensively. match_clusters already filters to
    # canonical_cluster_id IS NULL, but if the schema invariant is ever
    # violated we don't want a variant pointing at another variant.
    try:
        resolved = (
            client.table("clusters")
            .select("id, canonical_cluster_id")
            .eq("id", canonical_id)
            .single()
            .execute()
        )
        row = resolved.data
        if row and row.get("canonical_cluster_id"):
            return row["canonical_cluster_id"], embedding
    except Exception as e:  # noqa: BLE001
        print(f"  ! cluster dedupe: chain resolution failed: {e}")

    return canonical_id, embedding
