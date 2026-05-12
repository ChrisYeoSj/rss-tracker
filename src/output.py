"""Write a markdown digest of clusters and ideas."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .cluster import Cluster
from .extract import Problem
from .fetch import Article

DIGEST_DIR = Path("data/digests")


def write_digest(
    sector: str,
    clusters: list[Cluster],
    ideas_by_theme: dict[str, list[dict]],
    problems: list[Problem],
    articles: list[Article],
) -> Path:
    """Write a human-readable markdown digest for today's run."""
    DIGEST_DIR.mkdir(parents=True, exist_ok=True)
    date = datetime.now().strftime("%Y-%m-%d")
    path = DIGEST_DIR / f"{date}_{sector}.md"

    articles_by_id = {a.id: a for a in articles}
    total_problems = sum(len(c.problem_indices) for c in clusters)
    total_ideas = sum(len(ideas_by_theme.get(c.theme, [])) for c in clusters)

    lines: list[str] = []
    lines.append(f"# New Wave Digest — {sector} — {date}")
    lines.append("")
    lines.append(
        f"**{total_ideas} ideas** across **{len(clusters)} clusters** "
        f"from **{total_problems} problems** in **{len(articles)} articles**."
    )
    lines.append("")

    if not clusters:
        lines.append("_No clusters surfaced. Try adding more feeds or widening the sector._")
        path.write_text("\n".join(lines))
        return path

    lines.append("---")
    lines.append("")

    for cluster in clusters:
        lines.append(f"## {cluster.theme}")
        lines.append("")
        lines.append(cluster.description)
        lines.append("")
        lines.append(
            f"_Recurrence: {cluster.recurrence_count} · Avg severity: {cluster.severity_avg:.1f}_"
        )
        lines.append("")

        ideas = ideas_by_theme.get(cluster.theme, [])
        if not ideas:
            lines.append("_No non-obvious ideas surfaced for this cluster._")
            lines.append("")
        else:
            for idea in ideas:
                lines.append(f"### {idea.get('name', '(unnamed)')}")
                lines.append("")
                lines.append(f"**{idea.get('one_liner', '')}**")
                lines.append("")
                lines.append(f"- **Problem**: {idea.get('problem', '')}")
                lines.append(f"- **Solution**: {idea.get('solution', '')}")
                lines.append(f"- **Target customer**: {idea.get('target_customer', '')}")
                lines.append(f"- **Business model**: {idea.get('business_model', '')}")
                lines.append(f"- **Why now**: {idea.get('why_now', '')}")
                lines.append(f"- **Moat**: {idea.get('moat', '')}")
                competitors = idea.get("existing_competitors", [])
                comp_str = ", ".join(competitors) if competitors else "none identified"
                lines.append(f"- **Existing competitors**: {comp_str}")
                lines.append(f"- **Novelty**: {idea.get('novelty_score', '?')}/5")
                lines.append(f"- **Profitability**: {idea.get('profitability_score', '?')}/5")
                lines.append(f"- **Complexity**: {idea.get('complexity_score', '?')}/5 (lower = simpler)")
                lines.append(f"- **Time to market**: {idea.get('time_to_market_score', '?')}/5 (lower = faster, small team)")
                risks = idea.get("risks", [])
                if risks:
                    lines.append("- **Risks**:")
                    for r in risks:
                        lines.append(f"  - {r}")
                notes = idea.get("notes", "").strip()
                if notes:
                    lines.append(f"- _Notes_: {notes}")
                lines.append("")

        # Supporting article links
        supporting_urls: list[tuple[str, str, str]] = []
        seen_article_ids: set[str] = set()
        for idx in cluster.problem_indices:
            if idx >= len(problems):
                continue
            aid = problems[idx].article_id
            if aid in seen_article_ids:
                continue
            seen_article_ids.add(aid)
            article = articles_by_id.get(aid)
            if article:
                supporting_urls.append((article.title, article.url, article.source))

        if supporting_urls:
            lines.append("#### Supporting articles")
            lines.append("")
            for title, url, source in supporting_urls[:8]:
                lines.append(f"- [{title}]({url}) — _{source}_")
            lines.append("")

        lines.append("---")
        lines.append("")

    path.write_text("\n".join(lines))
    return path
