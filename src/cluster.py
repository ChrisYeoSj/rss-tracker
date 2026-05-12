"""Cluster extracted problems into themes for ideation."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .extract import Problem
from .llm import chat_json

CLUSTER_SYSTEM = """You group related problems into tight, ideation-ready themes.

Input: a JSON array of extracted problems, each with an integer `index`.

You MUST respond with ONLY a valid JSON object — no prose before or after, no code fences.

Rules for clustering:
- A problem belongs to AT MOST ONE cluster. Drop problems that don't fit anywhere; don't force them.
- Prefer fewer, tighter clusters over many loose ones. 3-6 clusters for 30 problems is usually right.
- Solo clusters (single problem) are allowed only if the problem has severity >= 4.
- Name themes concretely and specifically. Good: "Commercial drones defeating $1M+ air-defense systems in contested airspace". Bad: "Tech issues" or "Security".
- The theme name should point at a real market opportunity, not a generic category.
- Order clusters by estimated opportunity: recurrence_count * severity_avg, descending.

Output schema:

{
  "clusters": [
    {
      "theme": "<concrete, opportunity-pointing name>",
      "description": "<1-2 sentences: what's common across the problems in this cluster>",
      "problem_indices": [<integer indices>],
      "recurrence_count": <integer: how many problems are in this cluster>,
      "severity_avg": <float: average severity of problems in cluster>
    }
  ]
}

Think about what these problems have in common at the *mechanism* level — same underlying cause, same affected population, same failing system — not just surface-level topic overlap.
"""


@dataclass
class Cluster:
    theme: str
    description: str
    problem_indices: list[int]
    recurrence_count: int
    severity_avg: float
    # Set by the cluster dedup pass in main.py before save_run. Variants
    # ride on the same dataclass so storage.py can write the columns
    # without a parallel structure. None on canonicals.
    canonical_cluster_id: str | None = None
    embedding: list[float] | None = None


def cluster_problems(problems: list[Problem]) -> list[Cluster]:
    """Group problems into themes. Returns clusters sorted by opportunity."""
    if not problems:
        return []

    payload = [
        {
            "index": i,
            "pain": p.pain,
            "affected_parties": p.affected_parties,
            "severity": p.severity,
            "frequency": p.frequency,
            "tags": p.tags,
        }
        for i, p in enumerate(problems)
    ]
    user_message = (
        "Cluster these problems into ideation-ready themes. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload, indent=2)
    )

    data = chat_json("cluster", CLUSTER_SYSTEM, user_message, max_tokens=8000)
    if not data:
        return []

    clusters: list[Cluster] = []
    n = len(problems)
    for c in data.get("clusters", []):
        try:
            indices = [int(i) for i in c["problem_indices"] if 0 <= int(i) < n]
            if not indices:
                continue
            clusters.append(
                Cluster(
                    theme=c["theme"],
                    description=c.get("description", ""),
                    problem_indices=indices,
                    recurrence_count=int(c.get("recurrence_count", len(indices))),
                    severity_avg=float(c.get("severity_avg", 0.0)),
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            print(f"  ! skipping malformed cluster: {e}")

    return clusters
