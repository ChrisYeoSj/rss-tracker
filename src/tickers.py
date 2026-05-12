"""Tag articles with the publicly-traded tickers they mention.

Phase 2 of /stocks. Runs after save_run() in the daily pipeline so every new
article gets ticker tags inline; a separate backfill entry point chips
through legacy rows that pre-date this stage.

The model is told to be conservative — only emit a ticker when context makes
the company unambiguous. Single-letter tickers (F, T, V, etc.) are an easy
false-positive vector since they're also short English words; the prompt
explicitly warns against this and the validator drops anything that doesn't
look like a stock symbol.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any

from .fetch import Article
from .llm import chat_json
from .storage import _get_client, is_configured

TICKER_SYSTEM = """You identify publicly-traded company tickers mentioned in news articles.

You will receive a JSON array of articles, each with an article_id, title, and summary.

You MUST respond with ONLY a valid JSON object — no prose before or after, no code fences.

Rules:

1. Only emit ticker symbols for real, currently publicly-traded companies on a major exchange (NYSE, NASDAQ, LSE, TSX, ASX, HKEX, or major European/Asian primary listings).

2. Tickers MUST be uppercase. 1-5 letters typically, optionally followed by `.X` (e.g. `BRK.B`, `RY.TO` if context names a non-US exchange). No lowercase, no special characters other than `.` and `-`.

3. Normalize when context makes the company unambiguous:
   - "the iPhone maker" or "Cupertino" → AAPL
   - "Mark Zuckerberg's company" or "Facebook's parent" → META
   - "the EV maker Tesla" → TSLA
   But NOT when ambiguous: "the EV maker" alone could be TSLA, RIVN, LCID — skip.

4. SKIP these even when explicitly mentioned:
   - ETFs and mutual funds (SPY, QQQ, ARKK, …) — those are baskets, not companies.
   - Indices (S&P 500, Nasdaq, Dow) — they're indices, not tickers.
   - Cryptocurrencies (BTC, ETH, …) — not equities.
   - Private companies (Stripe, OpenAI, ByteDance, SpaceX) — no public ticker.
   - Government bonds, currencies, commodities.

5. SKIP false-positive single letters and short words. If a word like "F" or "ARM" or "PLAY" appears but the article isn't actually about Ford / Arm Holdings / Dave & Buster's, do NOT emit the ticker.

6. If an article has no clear ticker mentions, return an empty array for it. Don't force.

7. Each article_id from the input MUST appear in the output exactly once.

Output schema:

{
  "articles": [
    {
      "article_id": "<verbatim from input>",
      "tickers": ["AAPL", "NVDA"]
    }
  ]
}
"""

# Validator: A-Z, 1-6 chars, optional .X or -X suffix (e.g. BRK.B, RY.TO).
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9]{0,5}(?:[.\-][A-Z0-9]{1,4})?$")


def _normalize_ticker(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    t = raw.strip().upper().lstrip("$")
    if not _TICKER_RE.match(t):
        return None
    return t


def _validate(raw: dict, valid_ids: set[str]) -> dict[str, list[str]]:
    """Trust nothing; return only the article ids the LLM actually addressed.

    An article id appears in the result IFF the model returned an entry for it
    (with or without tickers). Articles the model dropped from its response
    are NOT included — leaving their `tickers` column NULL so the backfill
    workflow can retry them. This distinction matters: empty array means
    "processed, no tickers found", missing key means "the model didn't
    answer for this one".

    Hallucinated ids and malformed ticker strings are dropped silently.
    Duplicate article_ids in the response are ignored after the first.
    """
    out: dict[str, list[str]] = {}
    raw_articles = raw.get("articles", [])
    if not isinstance(raw_articles, list):
        return out
    for entry in raw_articles:
        if not isinstance(entry, dict):
            continue
        aid = entry.get("article_id")
        if not isinstance(aid, str) or aid not in valid_ids:
            continue
        if aid in out:
            continue
        raw_tickers = entry.get("tickers", [])
        if not isinstance(raw_tickers, list):
            out[aid] = []
            continue
        seen: list[str] = []
        for t in raw_tickers:
            normalized = _normalize_ticker(t)
            if normalized is None:
                continue
            if normalized not in seen:
                seen.append(normalized)
        out[aid] = seen
    return out


def _extract_batch(batch: list[Article]) -> dict[str, list[str]]:
    payload = [
        {
            "article_id": a.id,
            "title": a.title,
            "summary": a.summary,
        }
        for a in batch
    ]
    user_message = (
        "Identify tickers mentioned in these articles. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload, indent=2)
    )
    raw = chat_json("extract", TICKER_SYSTEM, user_message, max_tokens=4000)
    if raw is None:
        # Hard LLM failure: return empty map so the caller writes nothing.
        # Articles stay tickers IS NULL; the backfill workflow picks them up
        # on a future run. Crucially we do NOT mark them as "processed empty"
        # because that would skip them in backfill forever.
        return {}
    valid_ids = {a.id for a in batch}
    return _validate(raw, valid_ids)


def extract_tickers(
    articles: list[Article],
    batch_size: int = 15,
) -> dict[str, list[str]]:
    """Tag articles with mentioned tickers via the extract-stage model.

    Returns article_id -> list[str] only for articles the model addressed.
    Articles whose batch failed (or that the model silently dropped from its
    response) are NOT in the result — they keep tickers IS NULL and the
    backfill workflow retries them on a later run. An empty list value means
    "model said: no tickers", which gets persisted as '{}' to stop further
    retries.
    """
    if not articles:
        return {}
    result: dict[str, list[str]] = {}
    total_batches = (len(articles) + batch_size - 1) // batch_size
    for i in range(0, len(articles), batch_size):
        batch = articles[i : i + batch_size]
        print(f"  - tickers batch {i // batch_size + 1}/{total_batches}: {len(batch)} articles")
        result.update(_extract_batch(batch))
    return result


def tag_articles(article_to_tickers: dict[str, list[str]]) -> None:
    """Persist tickers to articles.tickers via per-row UPDATE.

    Bulk update of disparate rows isn't elegant in supabase-py; we issue one
    UPDATE per article. Batch sizes here are dozens, not thousands, so the
    chattiness is fine. If we end up tagging huge backfills frequently we'd
    move this to a single SQL statement via RPC.
    """
    client = _get_client()
    for article_id, tickers in article_to_tickers.items():
        try:
            (
                client.table("articles")
                .update({"tickers": tickers})
                .eq("id", article_id)
                .execute()
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ! failed to tag {article_id}: {e}", file=sys.stderr)


def _backfill_articles(limit: int) -> list[Article]:
    """Pull up to `limit` rows from articles where tickers IS NULL."""
    client = _get_client()
    resp = (
        client.table("articles")
        .select("id, title, url, summary, source, published, sector")
        .is_("tickers", "null")
        .order("inserted_at", desc=True)
        .limit(limit)
        .execute()
    )
    rows = resp.data or []
    out: list[Article] = []
    for r in rows:
        out.append(
            Article(
                id=r["id"],
                title=r.get("title", "") or "",
                url=r.get("url", "") or "",
                summary=r.get("summary"),
                source=r.get("source", "") or "",
                published=r.get("published"),
                sector=r.get("sector", "") or "",
            )
        )
    return out


def main() -> int:
    """Backfill / manual entry point: python -m src.tickers --backfill --limit 1000."""
    parser = argparse.ArgumentParser(description="Tag articles with tickers.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Pull untagged articles (tickers IS NULL) from Supabase and tag them.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Max articles to process this run (default 1000).",
    )
    args = parser.parse_args()

    if not args.backfill:
        parser.error("--backfill is required (no other modes implemented yet).")

    if not is_configured():
        print("Supabase not configured", file=sys.stderr)
        return 1
    if not os.getenv("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    print(f"Fetching up to {args.limit} untagged articles…")
    articles = _backfill_articles(args.limit)
    if not articles:
        print("Nothing to backfill.")
        return 0

    print(f"Tagging {len(articles)} articles…")
    tagged = extract_tickers(articles)
    tag_articles(tagged)
    processed = len(tagged)
    with_tickers = sum(1 for v in tagged.values() if v)
    skipped = len(articles) - processed
    suffix = f" ({skipped} skipped — will retry on next backfill)" if skipped else ""
    print(
        f"  done — {with_tickers}/{processed} processed articles received at least one ticker{suffix}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
