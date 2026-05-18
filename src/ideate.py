"""Generate startup ideas from problem clusters."""
from __future__ import annotations

import json

from .cluster import Cluster
from .extract import Problem
from .fetch import Article
from .llm import chat_json

IDEATE_SYSTEM = """You turn a cluster of related problems into concrete, non-obvious startup ideas.

You will receive:
- A cluster theme and description
- The problems grouped into the cluster (pain, affected parties, severity, tags)
- Sample article titles that contributed to the cluster

Output: 1-3 startup ideas, ordered by non-obviousness (most differentiated first).

You MUST respond with ONLY a valid JSON object — no prose before or after, no code fences.

Hard rules:

1. NO "AI for X" framings. Be specific about what the product actually does, how it works, and what makes it credible.

2. Every idea must have a concrete why_now — what changed in the last 12-18 months that makes this possible *now* and not five years ago? If you can't identify one, skip the idea.

3. Be honest about existing competitors. List known companies in `existing_competitors`. Use `novelty_score` to flag how crowded the space is (1 = very crowded, 5 = clear gap). DO NOT kill an idea just because competitors exist — instead, identify the *specific gap or angle* that a new entrant could exploit (cheaper, faster, different customer, new form factor, new regulation).

4. Target customer must be specific. "Enterprises" is not a customer; "regional community banks with 5-50 branches facing FFIEC exam pressure" is.

5. Do not hallucinate TAMs. If you don't know the market size, write "TAM unknown — depends on adoption by X" in notes. Better to be uncertain than to fabricate.

6. If the cluster really doesn't yield a workable idea, return an empty `ideas` array. Forcing bad ideas dilutes everything.

7. Score every idea on four 1-5 dimensions. Be calibrated — most ideas are 3s. Reserve 5s for genuinely exceptional cases and 1s for the deal-breakers.
   - `novelty_score`: 1 = saturated market with strong incumbents, 3 = real competitors but a defensible angle, 5 = clear unmet gap.
   - `profitability_score`: 1 = thin margins / capped TAM / heavy services, 3 = solid SaaS-like economics with realistic ARR ceiling, 5 = high-margin, expansion-friendly, large addressable spend.
   - `complexity_score` (lower is *better* — easier to build): 1 = a small team can ship a working v1 with off-the-shelf tooling, 3 = nontrivial systems / integrations work, 5 = deep R&D, novel ML, hardware, or heavy regulatory overhead.
   - `time_to_market_score` for a small team of 3-5 (lower is *better* — faster to first paying customer): 1 = weeks, 2 = ~3 months, 3 = ~6 months, 4 = ~12 months, 5 = 18+ months or requires regulatory clearance / partnerships before launch.

Output schema:

{
  "ideas": [
    {
      "name": "<short punchy placeholder name>",
      "one_liner": "<one sentence, what it does>",
      "problem": "<specific pain this addresses>",
      "solution": "<how it solves the problem, technical approach>",
      "target_customer": "<specific ICP>",
      "business_model": "<how it makes money>",
      "why_now": "<what changed recently>",
      "moat": "<defensibility: data, distribution, integrations, switching costs>",
      "risks": ["<top 2-3 risks>"],
      "existing_competitors": ["<known companies>"],
      "novelty_score": <integer 1-5>,
      "profitability_score": <integer 1-5>,
      "complexity_score": <integer 1-5>,
      "time_to_market_score": <integer 1-5>,
      "notes": "<caveats, open questions, things you don't know>",
      "tags": ["<2-5 short tags at the idea level — product category, business-model shape, customer archetype, motion (PLG / sales-led), specific tech wedge. Different abstraction than cluster tags: cluster tags describe the underlying problem space; idea tags describe THIS proposed product. Examples: 'vertical SaaS', 'workflow tool', 'API-first', 'compliance-led', 'SMB self-serve', 'data co-op'>"]
    }
  ]
}

Think like a founder pitching to a skeptical seed investor. If you can't answer "why now" and "what's the specific gap" with conviction, leave the idea out.
"""


def generate_ideas(
    cluster: Cluster,
    problems: list[Problem],
    articles: list[Article],
) -> list[dict]:
    """Generate 0-3 startup ideas for a single cluster."""
    articles_by_id = {a.id: a for a in articles}
    cluster_problems = [problems[i] for i in cluster.problem_indices]
    cluster_articles = [
        articles_by_id[p.article_id]
        for p in cluster_problems
        if p.article_id in articles_by_id
    ]
    seen_ids: set[str] = set()
    unique_articles: list[Article] = []
    for a in cluster_articles:
        if a.id not in seen_ids:
            seen_ids.add(a.id)
            unique_articles.append(a)

    payload = {
        "cluster_theme": cluster.theme,
        "cluster_description": cluster.description,
        "cluster_tags": cluster.tags or [],
        "recurrence_count": cluster.recurrence_count,
        "severity_avg": cluster.severity_avg,
        "problems": [
            {
                "pain": p.pain,
                "affected_parties": p.affected_parties,
                "severity": p.severity,
                "frequency": p.frequency,
                "why_now": p.why_now,
                "tags": p.tags,
            }
            for p in cluster_problems
        ],
        "sample_article_titles": [a.title for a in unique_articles[:8]],
    }
    user_message = (
        "Generate startup ideas for this cluster. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload, indent=2)
    )

    data = chat_json("ideate", IDEATE_SYSTEM, user_message, max_tokens=8000)
    if not data:
        return []

    return data.get("ideas", [])
