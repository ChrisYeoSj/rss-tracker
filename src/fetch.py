"""Fetch articles from RSS feeds with dedup across runs."""
from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import feedparser

CACHE_DIR = Path("data/cache")


@dataclass
class Article:
    id: str
    title: str
    url: str
    summary: str
    source: str
    published: str
    sector: str


def _article_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _seen_path() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / "seen.json"


def _load_seen() -> set[str]:
    p = _seen_path()
    if not p.exists():
        return set()
    try:
        return set(json.loads(p.read_text()))
    except (json.JSONDecodeError, OSError):
        return set()


def _save_seen(seen: set[str]) -> None:
    _seen_path().write_text(json.dumps(sorted(seen)))


_TAG_RE = re.compile(r"<[^>]+>")


def _clean_summary(s: str, max_chars: int = 1500) -> str:
    """Strip HTML tags and collapse whitespace. RSS summaries often contain markup."""
    if not s:
        return ""
    text = _TAG_RE.sub(" ", s)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def fetch_sector(
    sector: str,
    feeds: list[dict],
    max_per_feed: int = 20,
) -> list[Article]:
    """Fetch new articles from all feeds in a sector. Dedup by URL across runs."""
    seen = _load_seen()
    articles: list[Article] = []
    for feed in feeds:
        name = feed["name"]
        url = feed["url"]
        try:
            parsed = feedparser.parse(url)
        except Exception as e:  # noqa: BLE001 — any parse failure: skip and continue
            print(f"  ! feed failed: {name} ({e})")
            continue

        if parsed.bozo and not parsed.entries:
            print(f"  ! feed empty or malformed: {name}")
            continue

        n_new = 0
        for entry in parsed.entries[:max_per_feed]:
            link = getattr(entry, "link", None)
            if not link:
                continue
            aid = _article_id(link)
            if aid in seen:
                continue
            seen.add(aid)
            n_new += 1
            articles.append(
                Article(
                    id=aid,
                    title=getattr(entry, "title", "(untitled)"),
                    url=link,
                    summary=_clean_summary(getattr(entry, "summary", "")),
                    source=name,
                    published=getattr(entry, "published", ""),
                    sector=sector,
                )
            )
        print(f"  - {name}: {n_new} new")

    _save_seen(seen)
    return articles


def save_articles_snapshot(sector: str, articles: list[Article]) -> Path:
    """Snapshot today's articles to disk for reproducibility / debugging."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    from datetime import datetime

    date = datetime.now().strftime("%Y-%m-%d")
    p = CACHE_DIR / f"{date}_{sector}_articles.json"
    p.write_text(json.dumps([asdict(a) for a in articles], indent=2))
    return p
