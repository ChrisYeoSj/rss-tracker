"""Match tagged articles to active stock themes by thesis.

Runs after the tickers stage. For each article with non-empty tickers, asks
the LLM to read the article's title + summary alongside each active theme's
thesis and decide whether the article materially supports the thesis. The
decision is persisted as a (theme_id, article_id) link with the matched
tickers and a one-sentence reasoning.

Conservatism is the design goal: a passing mention of a ticker isn't a
match. The article must make a concrete claim that supports the thesis —
otherwise the matcher returns nothing for that theme.

Two entry points:
  - match_themes(articles) — called per pipeline run on articles tagged
    this run.
  - main() — backfill for legacy articles that have tickers but no theme
    matches yet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .fetch import Article
from .llm import chat_json
from .storage import _get_client, is_configured

THEME_MATCH_SYSTEM = """You match news articles to investment themes by thesis.

You will receive:
  - themes: a list of active investment themes, each with id, label, thesis, and a sample of curated tickers
  - article: a single article with title, summary, and the publicly-traded tickers it mentions

For each theme, decide whether the article materially supports the thesis. "Support" means the article makes a concrete claim about the mentioned tickers that aligns with the theme's mechanism — pricing power for Inflation Beneficiaries, structural commodity demand for Commodities Supercycle, AI-driven product wins for AI Application Layer Winners, and so on.

You MUST respond with ONLY a valid JSON object — no prose, no code fences.

Be CONSERVATIVE. Match only when:
  1. The article makes a substantive claim, not a passing mention. "AAPL closed up 1%" is not a match. "AAPL's services margin hit 70% on AI-feature uptake" is.
  2. The mentioned tickers are companies the thesis would naturally include — judge against the thesis itself, not just the example_tickers list.
  3. The mechanism in the article aligns with the mechanism in the thesis. A copper miner's earnings beat is Commodities Supercycle, not Inflation Beneficiaries (different mechanism even if both benefit from inflation).

Skip if:
  - The article only tangentially touches a relevant ticker.
  - The article is general market commentary without a theme-specific claim.
  - The mentioned tickers don't fit the thesis even if the article is substantive.

Multiple themes may match a single article when the claims genuinely apply to both — but err on the side of fewer, higher-quality matches.

Output schema:

{
  "matches": [
    {
      "theme_id": "<uuid of a matching theme from the input>",
      "matched_tickers": ["<tickers from article.mentioned_tickers that support this theme>"],
      "reasoning": "<one short sentence explaining the match>"
    }
  ]
}

If no themes match, return {"matches": []}. Don't force.
"""


def _load_active_themes() -> list[dict[str, Any]]:
    """Pull non-archived themes. The matcher uses thesis as the canonical
    truth and tickers as examples — both are passed to the prompt."""
    client = _get_client()
    resp = (
        client.table("stock_themes")
        .select("id, label, thesis, tickers")
        .eq("archived", False)
        .execute()
    )
    return list(resp.data or [])


def _is_uuid(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 36 and s.count("-") == 4


def _validate_matches(
    raw: dict,
    valid_theme_ids: set[str],
    valid_tickers: set[str],
) -> list[dict]:
    """Drop hallucinated theme ids and tickers; return clean match records."""
    out: list[dict] = []
    matches = raw.get("matches", [])
    if not isinstance(matches, list):
        return out
    seen_themes: set[str] = set()
    for m in matches:
        if not isinstance(m, dict):
            continue
        tid = m.get("theme_id")
        if not _is_uuid(tid) or tid not in valid_theme_ids:
            continue
        if tid in seen_themes:
            continue  # one match per theme per article
        seen_themes.add(tid)
        raw_tickers = m.get("matched_tickers", [])
        if not isinstance(raw_tickers, list):
            raw_tickers = []
        kept_tickers = [
            t for t in raw_tickers
            if isinstance(t, str) and t.upper() in valid_tickers
        ]
        reasoning = m.get("reasoning")
        out.append(
            {
                "theme_id": tid,
                "matched_tickers": kept_tickers,
                "reasoning": reasoning if isinstance(reasoning, str) else None,
            }
        )
    return out


def _match_one(
    article: Article,
    article_tickers: list[str],
    themes: list[dict],
) -> list[dict]:
    """One LLM call per article. Returns validated match records."""
    payload = {
        "themes": [
            {
                "id": t["id"],
                "label": t["label"],
                "thesis": t.get("thesis", ""),
                "example_tickers": t.get("tickers", []),
            }
            for t in themes
        ],
        "article": {
            "title": article.title,
            "summary": article.summary,
            "mentioned_tickers": article_tickers,
        },
    }
    user_message = (
        "Match this article to any supporting themes. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload, indent=2)
    )
    raw = chat_json("extract", THEME_MATCH_SYSTEM, user_message, max_tokens=1500)
    if raw is None:
        return []
    valid_theme_ids = {t["id"] for t in themes}
    valid_tickers = {t.upper() for t in article_tickers}
    return _validate_matches(raw, valid_theme_ids, valid_tickers)


def _persist_matches(article_id: str, matches: list[dict]) -> None:
    """Upsert per (theme_id, article_id). The unique constraint handles
    re-runs of the same article — we use upsert so backfill of legacy rows
    doesn't error when a match already exists.
    """
    if not matches:
        return
    client = _get_client()
    rows = [
        {
            "article_id": article_id,
            "theme_id": m["theme_id"],
            "matched_tickers": m["matched_tickers"],
            "reasoning": m["reasoning"],
        }
        for m in matches
    ]
    try:
        (
            client.table("stock_theme_articles")
            .upsert(rows, on_conflict="theme_id,article_id")
            .execute()
        )
    except Exception as e:  # noqa: BLE001
        print(f"  ! theme_match: failed to persist matches for {article_id}: {e}", file=sys.stderr)


def _stamp_processed(article_ids: list[str]) -> None:
    """Mark articles as having been through the matcher. Set when a per-
    article LLM call succeeds, regardless of whether matches resulted —
    that's how we avoid re-processing articles where the matcher correctly
    decided "no theme fits".

    Failed LLM calls don't stamp; backfill picks them up next run.
    """
    if not article_ids:
        return
    client = _get_client()
    now = _now_iso()
    # Supabase JS-style update with .in() filter; one round-trip per stamp
    # batch. We chunk to avoid massive IN clauses.
    for i in range(0, len(article_ids), 200):
        chunk = article_ids[i : i + 200]
        try:
            (
                client.table("articles")
                .update({"theme_matched_at": now})
                .in_("id", chunk)
                .execute()
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ! theme_match: failed to stamp {len(chunk)} articles: {e}", file=sys.stderr)


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def match_themes(articles: list[Article], article_tickers: dict[str, list[str]]) -> int:
    """Match each article to active themes. Returns number of total matches written.

    Articles with no tickers are skipped entirely — there's nothing to
    attach to a stock theme. For articles with tickers, we stamp
    theme_matched_at as long as the LLM call succeeds, even when zero
    matches are returned (so backfill stops re-fetching them). LLM
    failures leave the stamp NULL so backfill retries on a later run.
    """
    candidates = [a for a in articles if article_tickers.get(a.id)]
    if not candidates:
        return 0

    themes = _load_active_themes()
    if not themes:
        # No themes to match against — stamp anyway so we don't keep
        # re-pulling these articles every backfill until themes exist.
        _stamp_processed([a.id for a in candidates])
        return 0

    total_matches = 0
    stamped: list[str] = []
    for a in candidates:
        try:
            matches = _match_one(a, article_tickers[a.id], themes)
        except Exception as e:  # noqa: BLE001
            # Hard LLM failure — don't stamp; let backfill retry.
            print(f"  ! theme_match: LLM call failed for {a.id}: {e}", file=sys.stderr)
            continue
        if matches:
            _persist_matches(a.id, matches)
            total_matches += len(matches)
        # Stamp on any successful matcher invocation, including the zero-
        # match case. Decoupling stamp from match presence is the whole
        # point of the column.
        stamped.append(a.id)
    _stamp_processed(stamped)
    return total_matches


def _backfill_articles(limit: int) -> list[tuple[Article, list[str]]]:
    """Pull articles where the matcher hasn't run yet AND that have
    non-empty tickers (otherwise the matcher has nothing to do).

    `theme_matched_at IS NULL` is the canonical "needs processing" flag —
    set by match_themes after a successful matcher invocation regardless
    of whether matches resulted. The previous design used "no rows in
    stock_theme_articles" as a proxy, which incorrectly re-pulled articles
    the matcher had successfully decided not to match.
    """
    client = _get_client()
    resp = (
        client.table("articles")
        .select("id, title, url, summary, source, published, sector, tickers")
        .is_("theme_matched_at", "null")
        .not_.is_("tickers", "null")
        .order("inserted_at", desc=True)
        .limit(limit * 2)  # over-pull; Python step drops empty arrays
        .execute()
    )
    candidates = [r for r in (resp.data or []) if r.get("tickers")][:limit]
    if not candidates:
        return []

    out: list[tuple[Article, list[str]]] = []
    for c in candidates:
        out.append(
            (
                Article(
                    id=c["id"],
                    title=c.get("title", "") or "",
                    url=c.get("url", "") or "",
                    summary=c.get("summary"),
                    source=c.get("source", "") or "",
                    published=c.get("published"),
                    sector=c.get("sector", "") or "",
                ),
                list(c.get("tickers") or []),
            )
        )
    return out


def main() -> int:
    """Backfill: match legacy articles to themes."""
    parser = argparse.ArgumentParser(description="Match articles to stock themes.")
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Pull tagged articles without theme matches and run the matcher.",
    )
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    if not args.backfill:
        parser.error("--backfill is required (no other modes implemented yet).")

    if not is_configured():
        print("Supabase not configured", file=sys.stderr)
        return 1
    if not os.getenv("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    pairs = _backfill_articles(args.limit)
    if not pairs:
        print("Nothing to backfill.")
        return 0

    print(f"Matching {len(pairs)} articles to themes…")
    articles = [p[0] for p in pairs]
    tickers_map = {p[0].id: p[1] for p in pairs}
    total = match_themes(articles, tickers_map)
    print(f"  done — wrote {total} matches across {len(articles)} articles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
