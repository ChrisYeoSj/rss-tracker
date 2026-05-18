"""Persist pipeline results to Supabase Postgres."""
from __future__ import annotations

import os

from supabase import Client, create_client

from .cluster import Cluster
from .extract import Problem
from .fetch import Article


def _get_client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    return create_client(url, key)


def save_run(
    sector: str,
    articles: list[Article],
    problems: list[Problem],
    clusters: list[Cluster],
    ideas_by_theme: dict[str, list[dict]],
) -> str:
    """Persist one pipeline run end-to-end. Returns the digest_run id."""
    client = _get_client()

    run = (
        client.table("digest_runs")
        .insert(
            {
                "sector": sector,
                "article_count": len(articles),
                "problem_count": len(problems),
                "cluster_count": len(clusters),
                "idea_count": sum(len(v) for v in ideas_by_theme.values()),
            }
        )
        .execute()
    )
    run_id = run.data[0]["id"]

    if articles:
        client.table("articles").upsert(
            [
                {
                    "id": a.id,
                    "title": a.title,
                    "url": a.url,
                    "summary": a.summary,
                    "source": a.source,
                    "published": a.published,
                    "sector": a.sector,
                }
                for a in articles
            ]
        ).execute()

    problem_id_by_idx: dict[int, str] = {}
    if problems:
        problem_rows = [
            {
                "digest_run_id": run_id,
                "article_id": p.article_id,
                "pain": p.pain,
                "affected_parties": p.affected_parties,
                "severity": p.severity,
                "frequency": p.frequency,
                "why_now": p.why_now,
                "tags": p.tags,
            }
            for p in problems
        ]
        prob_result = client.table("problems").insert(problem_rows).execute()
        for idx, row in enumerate(prob_result.data):
            problem_id_by_idx[idx] = row["id"]

    cluster_id_by_theme: dict[str, str] = {}
    cluster_tags_by_theme: dict[str, list[str]] = {}
    inserted_clusters: list[dict] = []
    for c in clusters:
        ref_ids = [
            problem_id_by_idx[i]
            for i in c.problem_indices
            if i in problem_id_by_idx
        ]
        # Path 1 (aggregate up) + Path 2 (LLM emit) combine here. The
        # cluster's final tags are the union of every contributing
        # problem's tags plus whatever the cluster LLM emitted for this
        # cluster specifically. _merge_tags dedupes case-insensitively
        # while preserving the original casing of the first occurrence.
        contributing_problem_tags: list[str] = []
        for i in c.problem_indices:
            if i < len(problems):
                contributing_problem_tags.extend(problems[i].tags or [])
        cluster_tags = _merge_tags(contributing_problem_tags, c.tags or [])

        result = (
            client.table("clusters")
            .insert(
                {
                    "digest_run_id": run_id,
                    "sector": sector,
                    "theme": c.theme,
                    "description": c.description,
                    "recurrence_count": c.recurrence_count,
                    "severity_avg": c.severity_avg,
                    "problem_ids": ref_ids,
                    "tags": cluster_tags,
                    # Variant management — set by main.py's cluster dedup
                    # pass. None on canonicals; uuid on variants.
                    "canonical_cluster_id": c.canonical_cluster_id,
                    "embedding": c.embedding,
                }
            )
            .execute()
        )
        # Only canonical clusters keep an entry in cluster_id_by_theme.
        # Variant clusters never spawn ideas this run (main.py skipped
        # ideate for them), so leaving them out of the map is harmless and
        # makes the contract explicit: "this map is for cluster→idea
        # routing, and ideas only go to canonicals".
        row = result.data[0] if result.data else None
        if row:
            inserted_clusters.append(row)
            if not c.canonical_cluster_id:
                cluster_id_by_theme[c.theme] = row["id"]
                cluster_tags_by_theme[c.theme] = cluster_tags

    _attach_cluster_variants(client, inserted_clusters)

    idea_rows = []
    for theme, ideas in ideas_by_theme.items():
        cluster_id = cluster_id_by_theme.get(theme)
        if not cluster_id:
            continue
        parent_cluster_tags = cluster_tags_by_theme.get(theme, [])
        for idea in ideas:
            raw_idea_tags = idea.get("tags") or []
            if not isinstance(raw_idea_tags, list):
                raw_idea_tags = []
            idea_tags = _merge_tags(parent_cluster_tags, raw_idea_tags)
            idea_rows.append(
                {
                    "cluster_id": cluster_id,
                    "digest_run_id": run_id,
                    "sector": sector,
                    "name": idea.get("name", ""),
                    "one_liner": idea.get("one_liner", ""),
                    "problem": idea.get("problem", ""),
                    "solution": idea.get("solution", ""),
                    "target_customer": idea.get("target_customer", ""),
                    "business_model": idea.get("business_model", ""),
                    "why_now": idea.get("why_now", ""),
                    "moat": idea.get("moat", ""),
                    "risks": idea.get("risks", []),
                    "existing_competitors": idea.get("existing_competitors", []),
                    "novelty_score": idea.get("novelty_score"),
                    "profitability_score": idea.get("profitability_score"),
                    "complexity_score": idea.get("complexity_score"),
                    "time_to_market_score": idea.get("time_to_market_score"),
                    "notes": idea.get("notes", ""),
                    "tags": idea_tags,
                    # Variant management — set by the dedup pass in main.py.
                    # Both fields default to None when dedup is disabled or
                    # the model decided this is a novel idea.
                    "canonical_idea_id": idea.get("canonical_idea_id"),
                    "embedding": idea.get("embedding"),
                }
            )
    if idea_rows:
        result = client.table("ideas").insert(idea_rows).execute()
        _attach_variants(client, result.data or [])

    return run_id


def _merge_tags(*sources: list[str]) -> list[str]:
    """Union tags from any number of sources, deduping case-insensitively
    while preserving the original casing of the first occurrence. Order
    is stable (first-seen wins both for casing and position).

    Used at the cluster/idea write path to combine inherited tags (from
    contributing problems / parent cluster) with LLM-emitted tags from
    the current stage's prompt.
    """
    seen: dict[str, str] = {}
    out: list[str] = []
    for src in sources:
        for raw in src or []:
            if not isinstance(raw, str):
                continue
            t = raw.strip()
            if not t:
                continue
            key = t.lower()
            if key in seen:
                continue
            seen[key] = t
            out.append(t)
    return out


def _attach_cluster_variants(client: Client, inserted: list[dict]) -> None:
    """For each newly-inserted variant cluster, bump its canonical's
    variant_count and lift the canonical's recurrence/severity when the
    variant outscores it.

    Mirror of _attach_variants for ideas. recurrence_count and severity_avg
    are the cluster-level "scores" — a variant with higher recurrence
    means the theme is hotter now than when first observed, and lifting
    those onto the canonical keeps the leaderboard reflective of the
    latest evidence.
    """
    variants = [row for row in inserted if row.get("canonical_cluster_id")]
    if not variants:
        return

    for v in variants:
        canonical_id = v["canonical_cluster_id"]
        try:
            current = (
                client.table("clusters")
                .select("variant_count, recurrence_count, severity_avg")
                .eq("id", canonical_id)
                .single()
                .execute()
                .data
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ! cluster variant attach: failed to read canonical {canonical_id}: {e}")
            continue
        if not current:
            continue

        update: dict = {"variant_count": (current.get("variant_count") or 1) + 1}

        v_recurrence = v.get("recurrence_count") or 0
        c_recurrence = current.get("recurrence_count") or 0
        if v_recurrence > c_recurrence:
            update["recurrence_count"] = v_recurrence

        v_severity = v.get("severity_avg") or 0
        c_severity = current.get("severity_avg") or 0
        if v_severity > c_severity:
            update["severity_avg"] = v_severity

        try:
            client.table("clusters").update(update).eq("id", canonical_id).execute()
        except Exception as e:  # noqa: BLE001
            print(f"  ! cluster variant attach: failed to update canonical {canonical_id}: {e}")


def _attach_variants(client: Client, inserted: list[dict]) -> None:
    """For each newly-inserted variant, bump its canonical's variant_count and
    lift the canonical's base scores when the variant out-scores it.

    Runs sequentially per variant. Within one pipeline run only this run's
    own variants point at any given canonical, so there's no contention; the
    update is idempotent enough that a partial failure here doesn't corrupt
    state — at worst variant_count is one short and a future run re-bumps.
    """
    variants = [row for row in inserted if row.get("canonical_idea_id")]
    if not variants:
        return

    for v in variants:
        canonical_id = v["canonical_idea_id"]
        try:
            current = (
                client.table("ideas")
                .select(
                    "variant_count, signal_score, novelty_score, "
                    "profitability_score, complexity_score, time_to_market_score"
                )
                .eq("id", canonical_id)
                .single()
                .execute()
                .data
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ! variant attach: failed to read canonical {canonical_id}: {e}")
            continue
        if not current:
            continue

        update: dict = {"variant_count": (current.get("variant_count") or 1) + 1}

        # Lift base scores when the variant scores higher overall. signal_score
        # is a generated column; we update the four base fields and Postgres
        # recomputes it.
        v_signal = v.get("signal_score") or 0
        c_signal = current.get("signal_score") or 0
        if v_signal > c_signal:
            for k in (
                "novelty_score",
                "profitability_score",
                "complexity_score",
                "time_to_market_score",
            ):
                if v.get(k) is not None:
                    update[k] = v[k]

        try:
            client.table("ideas").update(update).eq("id", canonical_id).execute()
        except Exception as e:  # noqa: BLE001
            print(f"  ! variant attach: failed to update canonical {canonical_id}: {e}")


def is_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY"))
