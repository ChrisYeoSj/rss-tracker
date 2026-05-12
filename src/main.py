"""CLI entry point: python -m src.main --sector defense"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .cluster import cluster_problems
from .cluster_dedupe import find_canonical_cluster
from .extract import extract_problems
from .fetch import fetch_sector, save_articles_snapshot
from .ideate import generate_ideas
from .llm import model_for
from .output import write_digest
from .dedupe import find_canonical
from .embeddings import is_configured as embeddings_configured
from .storage import is_configured as supabase_configured
from .storage import save_run
from .theme_match import match_themes
from .themes import compute_themes, record_failure, record_themes
from .tickers import extract_tickers, tag_articles

def _load_sources(path: Path) -> dict[str, list[dict]]:
    """Read sector feeds. Accepts a single YAML file or a directory.

    When a directory is given, every file matching sources*.yaml is loaded
    and the resulting dicts are merged by top-level sector key. Lets us
    split sources by pipeline (sources-new-wave.yaml + sources-stocks.yaml)
    while keeping the call site simple.
    """
    if path.is_file():
        data = yaml.safe_load(path.read_text())
        return data if isinstance(data, dict) else {}
    if not path.is_dir():
        raise FileNotFoundError(f"Not a file or directory: {path}")
    merged: dict[str, list[dict]] = {}
    for f in sorted(path.glob("sources*.yaml")):
        data = yaml.safe_load(f.read_text())
        if isinstance(data, dict):
            merged.update(data)
    return merged


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="New Wave — surface startup ideas from daily news",
    )
    parser.add_argument(
        "--sector",
        default="defense",
        help="Sector key from config/sources.yaml (default: defense)",
    )
    parser.add_argument(
        "--config",
        default="config",
        help=(
            "Path to sources YAML file or directory. When a directory, the "
            "loader globs sources*.yaml and merges them by sector key — "
            "lets us split sources-new-wave.yaml from sources-stocks.yaml. "
            "Default: config/"
        ),
    )
    parser.add_argument(
        "--max-per-feed",
        type=int,
        default=20,
        help="Max articles per RSS feed (default: 20)",
    )
    args = parser.parse_args()

    if not os.getenv("OPENROUTER_API_KEY"):
        print(
            "OPENROUTER_API_KEY not set. Get one at https://openrouter.ai/keys "
            "and add it to .env or export it in your shell.",
            file=sys.stderr,
        )
        return 1

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    config = _load_sources(config_path)
    if args.sector not in config:
        print(
            f"Unknown sector '{args.sector}'. Available: {', '.join(sorted(config.keys()))}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Models: extract={model_for('extract')} "
        f"cluster={model_for('cluster')} ideate={model_for('ideate')}"
    )

    # 1. Fetch
    print(f"Fetching articles for sector: {args.sector}")
    articles = fetch_sector(
        args.sector,
        config[args.sector],
        max_per_feed=args.max_per_feed,
    )
    print(f"      {len(articles)} new articles total")
    if not articles:
        print("No new articles. Exiting.")
        return 0
    save_articles_snapshot(args.sector, articles)

    problems: list = []
    clusters: list = []
    ideas_by_theme: dict[str, list[dict]] = {}

    # 2. Extract problems. Sectors with no actionable signal in this batch
    #    just produce []; downstream stages handle that gracefully.
    print("Extracting problems")
    problems = extract_problems(articles)
    print(f"      {len(problems)} problems extracted")

    # 3. Cluster (only if any problems exist).
    if problems:
        print("Clustering problems into themes")
        clusters = cluster_problems(problems)
        print(f"      {len(clusters)} clusters")

        # 3.5. Cluster dedup — match each new cluster against recent
        # canonical clusters in the same sector. Variants get tagged so the
        # next loop skips the ideate stage for them; canonicals get an
        # embedding persisted for future matching.
        if clusters and supabase_configured() and embeddings_configured():
            print("Deduping clusters against recent canonicals")
            novel_clusters = 0
            variant_clusters = 0
            for cluster in clusters:
                try:
                    canonical_id, embedding = find_canonical_cluster(
                        cluster.theme, cluster.description, args.sector
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"  ! cluster dedupe failed for '{cluster.theme[:40]}': {e}")
                    canonical_id, embedding = None, None
                cluster.canonical_cluster_id = canonical_id
                cluster.embedding = embedding
                if canonical_id:
                    variant_clusters += 1
                else:
                    novel_clusters += 1
            print(
                f"      {novel_clusters} novel, {variant_clusters} variants "
                "(skipping ideate for variants)"
            )

        # 4. Ideate — canonical clusters only. Variant clusters have a
        # canonical that already covers the theme; generating fresh ideas
        # for them produces near-duplicates the idea-dedup pass would
        # collapse anyway, so we save the (expensive) Opus call.
        if clusters:
            canonical_clusters = [c for c in clusters if not c.canonical_cluster_id]
            if canonical_clusters:
                print(f"Generating ideas for {len(canonical_clusters)} canonical clusters")
                for i, cluster in enumerate(canonical_clusters, 1):
                    print(f"      cluster {i}/{len(canonical_clusters)}: {cluster.theme[:60]}")
                    ideas_by_theme[cluster.theme] = generate_ideas(cluster, problems, articles)

            total_ideas = sum(len(v) for v in ideas_by_theme.values())
            print(f"      {total_ideas} ideas generated")
            if not canonical_clusters:
                print("      (all clusters were variants — no new ideas this run)")

            # Dedup pass: each generated idea gets an embedding and either
            # keeps its canonical_idea_id at None (novel) or gets linked
            # to an existing canonical (variant). Skipped entirely when
            # OPENROUTER_API_KEY is unset — ideas are then inserted as
            # canonicals with no embedding, and the embeddings.yml
            # backfill workflow can fill them in later.
            if total_ideas > 0 and supabase_configured() and embeddings_configured():
                print("Deduping against recent canonicals")
                novel = 0
                variants = 0
                for theme, ideas in ideas_by_theme.items():
                    for idea in ideas:
                        try:
                            canonical_id, embedding = find_canonical(idea, args.sector)
                        except Exception as e:  # noqa: BLE001
                            print(f"  ! dedupe failed for '{idea.get('name', '?')[:40]}': {e}")
                            canonical_id, embedding = None, None
                        idea["canonical_idea_id"] = canonical_id
                        idea["embedding"] = embedding
                        if canonical_id:
                            variants += 1
                        else:
                            novel += 1
                print(f"      {novel} novel, {variants} variants of existing canonicals")
            elif total_ideas > 0 and not embeddings_configured():
                print(
                    "OPENROUTER_API_KEY not set; skipping dedup. Ideas will be inserted "
                    "as canonicals without embeddings."
                )

            path = write_digest(
                args.sector, clusters, ideas_by_theme, problems, articles
            )
            print(f"\nDigest written to {path}")

    # Save to Supabase. save_run is tolerant of empty problems/clusters/
    # ideas — investing runs typically land here with mostly-empty payloads
    # but still get a digest_run, articles, ticker tags, and theme matches.
    if supabase_configured():
        print("Persisting to Supabase")
        run_id: str | None = None
        try:
            run_id = save_run(
                args.sector, articles, problems, clusters, ideas_by_theme
            )
            print(f"      saved run {run_id}")
        except Exception as e:  # noqa: BLE001
            print(f"      ! Supabase write failed: {e}", file=sys.stderr)

        # Theme merge for Pain Signals momentum. Runs for every sector;
        # sectors with no clusters produce a no-op snapshot.
        if run_id:
            print("Computing pain theme momentum")
            try:
                payload = compute_themes(args.sector)
                if payload is None:
                    print("      no clusters yet, skipping merge")
                else:
                    record_themes(args.sector, payload, run_id, "pipeline")
                    print(
                        f"      recorded {len(payload['theme_groups'])} groups "
                        f"({len(payload['ungrouped_clusters'])} solo)"
                    )
            except Exception as e:  # noqa: BLE001
                print(
                    f"::warning::theme merge failed for {args.sector}: {e}",
                    file=sys.stderr,
                )
                try:
                    record_failure(args.sector, str(e))
                except Exception as inner:  # noqa: BLE001
                    print(f"      ! also failed to record failure: {inner}", file=sys.stderr)

        # Ticker tagging for /stocks. Runs for every sector — a defense
        # article mentioning LMT should still surface in HALO theme matches.
        # Soft failure: any article a batch couldn't process keeps tickers IS
        # NULL and gets retried by the tickers.yml backfill.
        tagged: dict[str, list[str]] = {}
        if run_id and articles:
            print("Tagging articles with tickers")
            try:
                tagged = extract_tickers(articles)
                tag_articles(tagged)
                processed = len(tagged)
                with_tickers = sum(1 for v in tagged.values() if v)
                skipped = len(articles) - processed
                suffix = f" ({skipped} skipped — backfill will retry)" if skipped else ""
                print(
                    f"      tagged {with_tickers}/{processed} processed articles "
                    f"with tickers{suffix}"
                )
            except Exception as e:  # noqa: BLE001
                print(
                    f"::warning::ticker tagging failed for {args.sector}: {e}",
                    file=sys.stderr,
                )

        # Theme matching for /stocks. Runs for every sector — articles with
        # tickers from any feed can match a stock theme by thesis. Soft fail.
        if run_id and tagged:
            try:
                matches = match_themes(articles, tagged)
                if matches:
                    print(f"      matched articles to themes: {matches} link(s)")
            except Exception as e:  # noqa: BLE001
                print(
                    f"::warning::theme matching failed for {args.sector}: {e}",
                    file=sys.stderr,
                )
    else:
        print(
            "Supabase not configured (SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY); "
            "skipping DB write."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
