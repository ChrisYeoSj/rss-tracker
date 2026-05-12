"""Embedding wrapper for variant management.

Uses OpenRouter's /embeddings endpoint with OpenAI's text-embedding-3-small
(1536 dims). Reuses the existing OpenRouter-pointed OpenAI client from
src/llm.py — same OPENROUTER_API_KEY as chat, no additional secrets to
provision. Cost is roughly $0.02/1M tokens at standard pricing; at typical
pipeline volumes this rounds to a few cents per day.

Two entry points:
  - embed_text / embed_batch / compose_idea_text — used by the dedup pass
    in main.py to embed newly-generated ideas before the canonical match.
  - main() — backfill script for legacy rows. The daily pipeline embeds
    new ideas inline; this fills in the existing corpus so match_ideas
    has something to compare against.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from .llm import get_client

# OpenRouter prefixes the provider on the model id. Swappable to
# `openai/text-embedding-3-large` (3072 dims) or other providers' models if
# you want — bumping the column dimensionality requires a migration.
EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIM = 1536  # mirrors the vector(1536) column in ideas


def is_configured() -> bool:
    """True when OPENROUTER_API_KEY is set — same gate as the chat side."""
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def embed_text(text: str) -> list[float]:
    """Single-string embedding. Empty/whitespace input returns a zero vector."""
    text = text.strip()
    if not text:
        return [0.0] * EMBEDDING_DIM
    client = get_client()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return list(resp.data[0].embedding)


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Batch embedding for backfill. OpenRouter mirrors OpenAI's batch
    semantics — up to 2048 inputs per call.
    """
    if not texts:
        return []
    cleaned = [t.strip() if t and t.strip() else " " for t in texts]
    client = get_client()
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=cleaned)
    # API guarantees response order matches input order.
    return [list(d.embedding) for d in resp.data]


def compose_idea_text(idea: dict[str, Any]) -> str:
    """Project an idea dict to the text we embed.

    Name + one-liner + problem captures the gist while keeping the input
    short enough that surface vocabulary doesn't dominate. Solution / business
    model are skipped on purpose — those vary in framing for the *same*
    underlying idea, which is the noise we're trying to deduplicate.
    """
    parts = [
        idea.get("name", ""),
        idea.get("one_liner") or "",
        idea.get("problem") or "",
    ]
    return ". ".join(p.strip() for p in parts if p and p.strip())


def _compose_cluster_text(row: dict) -> str:
    """Cluster-side equivalent of compose_idea_text — theme + description."""
    parts = [row.get("theme", "") or "", row.get("description") or ""]
    return ". ".join(p.strip() for p in parts if p and p.strip())


def _backfill_ideas(client, limit: int, batch_size: int) -> int:
    print(f"Fetching up to {limit} ideas with no embedding…")
    resp = (
        client.table("ideas")
        .select("id, name, one_liner, problem, source")
        .is_("embedding", "null")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    rows = resp.data or []
    # Skip user/combine ideas — they don't participate in variant matching,
    # so embedding them is wasted spend.
    rows = [r for r in rows if r.get("source") in (None, "pipeline")]
    if not rows:
        print("Nothing to backfill (ideas).")
        return 0
    return _embed_and_write(client, "ideas", rows, compose_idea_text, batch_size)


def _backfill_clusters(client, limit: int, batch_size: int) -> int:
    print(f"Fetching up to {limit} clusters with no embedding…")
    resp = (
        client.table("clusters")
        .select("id, theme, description")
        .is_("embedding", "null")
        .order("digest_run_id", desc=True)
        .limit(limit)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        print("Nothing to backfill (clusters).")
        return 0
    return _embed_and_write(client, "clusters", rows, _compose_cluster_text, batch_size)


def _embed_and_write(client, table: str, rows: list[dict], compose, batch_size: int) -> int:
    print(f"Embedding {len(rows)} {table} in batches of {batch_size}…")
    failures = 0
    total_batches = (len(rows) + batch_size - 1) // batch_size
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        texts = [compose(r) for r in batch]
        try:
            vecs = embed_batch(texts)
        except Exception as e:  # noqa: BLE001
            print(f"  ! batch {i // batch_size + 1} failed: {e}", file=sys.stderr)
            failures += len(batch)
            continue
        for row, vec in zip(batch, vecs):
            try:
                client.table(table).update({"embedding": vec}).eq("id", row["id"]).execute()
            except Exception as e:  # noqa: BLE001
                print(f"  ! failed to write embedding for {row['id']}: {e}", file=sys.stderr)
                failures += 1
        print(f"  - batch {i // batch_size + 1}/{total_batches} done")
    succeeded = len(rows) - failures
    print(f"  done — {succeeded}/{len(rows)} {table} embeddings written")
    return failures


def main() -> int:
    """Backfill embeddings for ideas and/or clusters where embedding IS NULL.

    The daily pipeline embeds new rows inline; this fills in legacy data
    so match_ideas / match_clusters have a complete searchable corpus.
    """
    parser = argparse.ArgumentParser(description="Backfill embeddings for legacy rows.")
    parser.add_argument(
        "--target",
        choices=["ideas", "clusters", "all"],
        default="ideas",
        help="Which table to backfill (default: ideas, for back-compat).",
    )
    parser.add_argument("--limit", type=int, default=2000, help="Max rows to process per target.")
    parser.add_argument("--batch-size", type=int, default=200, help="OpenAI batch size per call.")
    args = parser.parse_args()

    if not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY")):
        print("Supabase not configured", file=sys.stderr)
        return 1
    if not is_configured():
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    # Local import to avoid a hard dep on supabase at module import time.
    from .storage import _get_client

    client = _get_client()
    failures = 0
    if args.target in ("ideas", "all"):
        failures += _backfill_ideas(client, args.limit, args.batch_size)
    if args.target in ("clusters", "all"):
        failures += _backfill_clusters(client, args.limit, args.batch_size)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
