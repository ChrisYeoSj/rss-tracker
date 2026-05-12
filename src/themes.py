"""Theme merge for Pain Signals momentum.

Each pipeline run, after save_run() commits, we group recent clusters across
runs into themes via one LLM call, then write the result to the snapshot +
history tables atomically through pain_theme_record(). Trajectory and stable
ids are computed deterministically post-LLM — the model only does the
grouping judgment.

Same module is invoked by:
  - main.py (per pipeline run, after save_run)
  - python -m src.themes --sector X (manual / backfill workflow)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

from .llm import chat_json
from .storage import _get_client, is_configured

# Defaults — tunable. We cap input fan-out so the merge prompt stays within
# any modern model's context window even on a long-lived sector.
DEFAULT_WINDOW_RUNS = 30  # ~75 clusters at steady state
HALF_WINDOW_FRACTION = 0.5  # split window in half for trajectory comparison
RISING_RATIO = 1.5
FADING_RATIO = 0.6

THEMES_SYSTEM = """You group news-derived problem clusters into themes.

You will receive a JSON array of clusters. Each cluster has:
  - id: a uuid (treat as opaque, copy verbatim)
  - theme: the cluster's existing label (1 line)
  - description: 1-2 sentences explaining the cluster

These clusters were produced by separate pipeline runs over time. Many are
duplicates or near-duplicates that should merge into a single theme group.

You MUST respond with ONLY a valid JSON object — no prose, no code fences.

Rules for grouping:

1. Group clusters by *underlying mechanism*, not surface topic. Two clusters
   about "drone defense" can mean very different things if one is about
   counter-UAS hardware in active combat and the other is about commercial
   airport security. Don't merge those.

2. A cluster belongs to AT MOST ONE group. Solo clusters (only one
   contributing cluster) are allowed and useful — they often represent the
   newest signals.

3. Name groups concretely. "Counter-UAS in contested airspace" beats "Drone
   problems". The label should point at a market opportunity, not a category.

4. Description should explain what's common across the contributing
   clusters, in 1-2 sentences.

5. Every input cluster id MUST appear in the output, either inside a group's
   contributing_cluster_ids or in ungrouped_cluster_ids. Do not drop, invent,
   or repeat ids.

Output schema:

{
  "theme_groups": [
    {
      "label": "<concrete, opportunity-pointing name>",
      "description": "<1-2 sentences explaining what's common>",
      "contributing_cluster_ids": ["<uuid>", "..."]
    }
  ],
  "ungrouped_cluster_ids": ["<uuid>", "..."]
}
"""


@dataclass
class ClusterRow:
    cluster_id: str
    run_id: str
    run_at: str  # ISO8601
    theme: str
    description: str
    recurrence_count: int
    severity_avg: float


def _fetch_recent_clusters(sector: str, window_runs: int) -> list[ClusterRow]:
    """Fetch up to window_runs most recent runs of clusters for a sector."""
    client = _get_client()

    runs_resp = (
        client.table("digest_runs")
        .select("id, run_at")
        .eq("sector", sector)
        .order("run_at", desc=True)
        .limit(window_runs)
        .execute()
    )
    runs = runs_resp.data or []
    if not runs:
        return []

    run_id_to_at = {r["id"]: r["run_at"] for r in runs}
    run_ids = list(run_id_to_at.keys())

    # Filter to canonical clusters only — variants are duplicates of a
    # canonical that's already in the candidate pool, and including both
    # would distort the LLM merge (two near-identical inputs increase the
    # apparent recurrence of the theme without adding information).
    clusters_resp = (
        client.table("clusters")
        .select("id, digest_run_id, theme, description, recurrence_count, severity_avg")
        .in_("digest_run_id", run_ids)
        .is_("canonical_cluster_id", "null")
        .execute()
    )
    rows: list[ClusterRow] = []
    for c in clusters_resp.data or []:
        run_id = c["digest_run_id"]
        rows.append(
            ClusterRow(
                cluster_id=c["id"],
                run_id=run_id,
                run_at=run_id_to_at.get(run_id, ""),
                theme=c.get("theme", "") or "",
                description=c.get("description", "") or "",
                recurrence_count=int(c.get("recurrence_count") or 0),
                severity_avg=float(c.get("severity_avg") or 0.0),
            )
        )
    # Oldest -> newest so the LLM sees temporal order if it cares.
    rows.sort(key=lambda r: r.run_at)
    return rows


def _validate_grouping(
    grouping: dict[str, Any],
    valid_ids: set[str],
) -> tuple[list[dict], list[str]]:
    """Strict validator. Raises ValueError on any malformed output.

    Returns (theme_groups, ungrouped_cluster_ids) with hallucinated ids stripped
    and missing ids relocated to ungrouped. Each input id appears exactly once
    across the result.
    """
    if not isinstance(grouping, dict):
        raise ValueError("grouping must be a dict")

    raw_groups = grouping.get("theme_groups")
    if not isinstance(raw_groups, list):
        raise ValueError("theme_groups must be a list")

    seen: set[str] = set()
    out_groups: list[dict] = []
    for g in raw_groups:
        if not isinstance(g, dict):
            continue
        label = g.get("label")
        description = g.get("description", "")
        ids = g.get("contributing_cluster_ids")
        if not isinstance(label, str) or not label.strip():
            continue
        if not isinstance(ids, list):
            continue
        kept: list[str] = []
        for cid in ids:
            if not isinstance(cid, str):
                continue
            if cid not in valid_ids:
                continue  # drop hallucinated id
            if cid in seen:
                continue  # drop duplicate assignment
            seen.add(cid)
            kept.append(cid)
        if not kept:
            continue
        out_groups.append(
            {
                "label": label.strip(),
                "description": description.strip() if isinstance(description, str) else "",
                "contributing_cluster_ids": kept,
            }
        )

    raw_ungrouped = grouping.get("ungrouped_cluster_ids", [])
    if not isinstance(raw_ungrouped, list):
        raw_ungrouped = []
    ungrouped: list[str] = []
    for cid in raw_ungrouped:
        if isinstance(cid, str) and cid in valid_ids and cid not in seen:
            seen.add(cid)
            ungrouped.append(cid)

    # Anything the model missed entirely → ungrouped.
    for cid in valid_ids - seen:
        ungrouped.append(cid)

    return out_groups, ungrouped


def _stable_group_id(cluster_ids: list[str]) -> str:
    """Hash the sorted contributing ids so the same set always yields the same
    group id, even if the LLM relabels the group on a later run.
    """
    h = hashlib.sha256(",".join(sorted(cluster_ids)).encode()).hexdigest()
    return h[:16]


def _trajectory(
    contributing_ids: list[str],
    by_id: dict[str, ClusterRow],
    window_run_ids_oldest_first: list[str],
) -> tuple[str, int, int]:
    """Classify rising / evergreen / fading by comparing how many contributing
    clusters fall in the most recent half of the window vs. the prior half.
    """
    n = len(window_run_ids_oldest_first)
    split = max(1, int(n * HALF_WINDOW_FRACTION))
    prior_run_ids = set(window_run_ids_oldest_first[: n - split])
    current_run_ids = set(window_run_ids_oldest_first[n - split :])

    current = sum(
        1 for cid in contributing_ids
        if by_id.get(cid) and by_id[cid].run_id in current_run_ids
    )
    prior = sum(
        1 for cid in contributing_ids
        if by_id.get(cid) and by_id[cid].run_id in prior_run_ids
    )

    if prior == 0 and current > 0:
        traj = "rising"
    elif current == 0 and prior > 0:
        traj = "fading"
    elif prior > 0 and current >= prior * RISING_RATIO:
        traj = "rising"
    elif prior > 0 and current <= prior * FADING_RATIO:
        traj = "fading"
    else:
        traj = "evergreen"
    return traj, current, prior


def compute_themes(sector: str, window_runs: int = DEFAULT_WINDOW_RUNS) -> dict | None:
    """Compute the theme momentum payload for a sector.

    Returns the payload ready to record, or None when there's nothing to
    compute (no clusters in window). Raises on hard failures (LLM unavailable,
    validation failure) so the caller's try/except can record the error.
    """
    rows = _fetch_recent_clusters(sector, window_runs)
    if not rows:
        return None

    by_id = {r.cluster_id: r for r in rows}
    valid_ids = set(by_id.keys())

    # Distinct run ids in the window, oldest -> newest. Drives half-window split.
    seen_runs: list[str] = []
    seen_set: set[str] = set()
    for r in rows:
        if r.run_id not in seen_set:
            seen_set.add(r.run_id)
            seen_runs.append(r.run_id)

    # Single cluster: no LLM needed, trivial group.
    if len(rows) == 1:
        only = rows[0]
        gid = _stable_group_id([only.cluster_id])
        traj, current, prior = _trajectory([only.cluster_id], by_id, seen_runs)
        return _build_payload(
            sector=sector,
            rows=rows,
            window_run_ids=seen_runs,
            theme_groups=[
                {
                    "id": gid,
                    "label": only.theme,
                    "description": only.description,
                    "trajectory": traj,
                    "current_half_count": current,
                    "prior_half_count": prior,
                    "opportunity_score": only.recurrence_count * only.severity_avg,
                    "contributing_clusters": [_cluster_summary(only)],
                }
            ],
            ungrouped_clusters=[],
        )

    # Build the LLM input — only theme + description, keep tokens tight.
    payload_in = [
        {"id": r.cluster_id, "theme": r.theme, "description": r.description}
        for r in rows
    ]
    user_message = (
        "Group these clusters into themes. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload_in, indent=2)
    )

    # Bigger cap than other stages: output is one entry per input cluster id,
    # so for 150 input clusters we can need 6-10k tokens easily.
    raw = chat_json("cluster", THEMES_SYSTEM, user_message, max_tokens=16000)
    if raw is None:
        raise RuntimeError("themes LLM call returned no usable JSON")

    groups_in, ungrouped_in = _validate_grouping(raw, valid_ids)

    enriched_groups = []
    for g in groups_in:
        cids = g["contributing_cluster_ids"]
        gid = _stable_group_id(cids)
        traj, current, prior = _trajectory(cids, by_id, seen_runs)
        opp = sum(
            by_id[cid].recurrence_count * by_id[cid].severity_avg
            for cid in cids
            if cid in by_id
        )
        enriched_groups.append(
            {
                "id": gid,
                "label": g["label"],
                "description": g["description"],
                "trajectory": traj,
                "current_half_count": current,
                "prior_half_count": prior,
                "opportunity_score": round(opp, 2),
                "contributing_clusters": [_cluster_summary(by_id[cid]) for cid in cids if cid in by_id],
            }
        )
    # Sort: rising first by opportunity, then evergreen, then fading.
    traj_rank = {"rising": 0, "evergreen": 1, "fading": 2}
    enriched_groups.sort(
        key=lambda g: (traj_rank.get(g["trajectory"], 3), -g["opportunity_score"])
    )

    ungrouped_clusters = [_cluster_summary(by_id[cid]) for cid in ungrouped_in if cid in by_id]

    return _build_payload(
        sector=sector,
        rows=rows,
        window_run_ids=seen_runs,
        theme_groups=enriched_groups,
        ungrouped_clusters=ungrouped_clusters,
    )


def _cluster_summary(r: ClusterRow) -> dict:
    return {
        "cluster_id": r.cluster_id,
        "run_id": r.run_id,
        "run_at": r.run_at,
        "theme": r.theme,
        "recurrence_count": r.recurrence_count,
        "severity_avg": r.severity_avg,
    }


def _build_payload(
    sector: str,
    rows: list[ClusterRow],
    window_run_ids: list[str],
    theme_groups: list[dict],
    ungrouped_clusters: list[dict],
) -> dict:
    return {
        "sector": sector,
        "window": {
            "run_count": len(window_run_ids),
            "first_run_at": rows[0].run_at if rows else None,
            "last_run_at": rows[-1].run_at if rows else None,
        },
        "theme_groups": theme_groups,
        "ungrouped_clusters": ungrouped_clusters,
    }


def record_themes(sector: str, payload: dict, latest_run_id: str, computed_by: str) -> None:
    """Atomic upsert + history-append via the pain_theme_record() function."""
    client = _get_client()
    client.rpc(
        "pain_theme_record",
        {
            "p_sector": sector,
            "p_payload": payload,
            "p_latest_run_id": latest_run_id,
            "p_computed_by": computed_by,
        },
    ).execute()


def record_failure(sector: str, error: str) -> None:
    """Bump last_attempted_at + last_error without touching the payload."""
    client = _get_client()
    client.rpc(
        "pain_theme_record_failure",
        {"p_sector": sector, "p_error": error[:1000]},
    ).execute()


def _latest_run_id(sector: str) -> str | None:
    client = _get_client()
    resp = (
        client.table("digest_runs")
        .select("id")
        .eq("sector", sector)
        .order("run_at", desc=True)
        .limit(1)
        .execute()
    )
    if resp.data:
        return resp.data[0]["id"]
    return None


def main() -> int:
    """Backfill / manual entry point: python -m src.themes --sector defense."""
    parser = argparse.ArgumentParser(description="Recompute pain theme momentum for a sector.")
    parser.add_argument("--sector", required=True, help="Sector to recompute")
    parser.add_argument("--window-runs", type=int, default=DEFAULT_WINDOW_RUNS)
    parser.add_argument(
        "--computed-by",
        default="backfill",
        choices=["backfill", "manual", "manual_revert"],
    )
    args = parser.parse_args()

    if not is_configured():
        print("Supabase not configured", file=sys.stderr)
        return 1
    if not os.getenv("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 1

    try:
        payload = compute_themes(args.sector, window_runs=args.window_runs)
    except Exception as e:  # noqa: BLE001
        print(f"::warning::theme merge failed for {args.sector}: {e}", file=sys.stderr)
        try:
            record_failure(args.sector, str(e))
        except Exception as inner:  # noqa: BLE001
            print(f"  ! also failed to record failure: {inner}", file=sys.stderr)
        return 1

    if payload is None:
        print(f"  no clusters yet for {args.sector}, skipping")
        return 0

    run_id = _latest_run_id(args.sector)
    if not run_id:
        print(f"  no digest_runs for {args.sector}, skipping", file=sys.stderr)
        return 0

    record_themes(args.sector, payload, run_id, args.computed_by)
    print(
        f"  recorded {len(payload['theme_groups'])} groups "
        f"({len(payload['ungrouped_clusters'])} solo) for {args.sector}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
