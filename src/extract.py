"""Extract problem signals from articles via OpenRouter."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .fetch import Article
from .llm import chat_json

EXTRACTION_SYSTEM = """You analyze news articles to surface underlying *problems* that could seed startup ideas.

Your job is precision, not quantity. A "problem" is a specific pain felt by a specific group, ideally tied to a recent or growing condition.

GOOD (specific, actionable):
- "Rural hospitals are closing because Medicare reimbursement doesn't cover non-emergency ambulance transport"
- "Sub-$500 commercial drones are defeating $100K+ air-defense systems in Ukraine"
- "Small municipal water utilities can't afford continuous lead monitoring after federal mandate"
- "Warehouse injury rates rising as e-commerce volume outpaces staffing"

BAD (too vague or not a problem):
- "Healthcare is bad"
- "Drones are a problem"
- "There is war"
- "Politicians disagree on X"

For each article, identify 0-3 discrete problems. Quality over quantity: empty is fine if the article has no actionable problem. Do not force ideas onto celebrity gossip, sports, weather, or political punditry.

You MUST respond with ONLY a valid JSON object — no prose before or after, no code fences.

Output format:

{
  "articles": [
    {
      "article_id": "<string, verbatim from input>",
      "problems": [
        {
          "pain": "<1-2 sentences; specific pain and who feels it>",
          "affected_parties": "<who is hurt>",
          "severity": <integer 1-5; 1=mild annoyance, 3=meaningful harm or cost, 5=loss of life / existential>,
          "frequency": "<one of: one-off | recurring | growing>",
          "why_now": "<what changed recently; 'unclear' if not obvious from the article>",
          "tags": ["<2-5 short topical tags>"]
        }
      ]
    }
  ]
}

Rules:
- If an article has no actionable problem, return an empty `problems` array for it — never force.
- Extract independently per article even if multiple articles cover the same theme (dedup happens downstream).
- Do not invent facts the article doesn't support.
- Prefer problems where a technical product could plausibly help. Skip pure policy disputes, legal battles without a technology angle, and celebrity news.

Think carefully about what is actually painful, to whom, and why now. The "why_now" field is especially important — it separates opportunities from perennial issues.
"""


@dataclass
class Problem:
    article_id: str
    pain: str
    affected_parties: str
    severity: int
    frequency: str
    why_now: str
    tags: list[str]


def _extract_batch(batch: list[Article]) -> list[Problem]:
    payload = [
        {
            "article_id": a.id,
            "title": a.title,
            "summary": a.summary,
            "source": a.source,
        }
        for a in batch
    ]
    user_message = (
        "Extract problems from these articles. Respond with JSON matching the schema in your instructions.\n\n"
        + json.dumps(payload, indent=2)
    )

    data = chat_json("extract", EXTRACTION_SYSTEM, user_message, max_tokens=8000)
    if not data:
        return []

    problems: list[Problem] = []
    for entry in data.get("articles", []):
        aid = entry.get("article_id", "")
        for p in entry.get("problems", []):
            try:
                problems.append(
                    Problem(
                        article_id=aid,
                        pain=p["pain"],
                        affected_parties=p.get("affected_parties", ""),
                        severity=int(p.get("severity", 3)),
                        frequency=p.get("frequency", "recurring"),
                        why_now=p.get("why_now", "unclear"),
                        tags=list(p.get("tags", [])),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                print(f"  ! skipping malformed problem: {e}")
    return problems


def extract_problems(
    articles: list[Article],
    batch_size: int = 10,
) -> list[Problem]:
    """Extract problems from articles, batched to manage per-call cost and latency."""
    problems: list[Problem] = []
    total_batches = (len(articles) + batch_size - 1) // batch_size
    for i in range(0, len(articles), batch_size):
        batch = articles[i : i + batch_size]
        print(f"  - batch {i // batch_size + 1}/{total_batches}: {len(batch)} articles")
        problems.extend(_extract_batch(batch))
    return problems
