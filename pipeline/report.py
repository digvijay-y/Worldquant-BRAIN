"""Markdown reporting for evaluated Alpha candidates."""

from __future__ import annotations

from collections import defaultdict

from .evaluation import Evaluation, rank_evaluations


def render_markdown(evaluations: list[Evaluation], *, title: str = "Alpha Research Report", top_k: int = 5) -> str:
    groups: dict[tuple[str, str], list[Evaluation]] = defaultdict(list)
    for evaluation in evaluations:
        groups[(evaluation.metrics.region or "unknown", evaluation.metrics.category)].append(evaluation)

    lines = [f"# {title}", "", f"Total evaluated: {len(evaluations)}", ""]
    if not groups:
        lines.append("No evaluations available.")
        return "\n".join(lines) + "\n"

    for (region, category), items in sorted(groups.items()):
        ranked = rank_evaluations(items)[:top_k]
        lines.extend([f"## {region} — {category}", ""])
        if not ranked:
            lines.append("No candidates passed the configured gates.")
            lines.append("")
            continue
        lines.extend(["| Rank | Alpha ID | Fitness | Sharpe | Turnover | Status |", "|---:|---|---:|---:|---:|---|"])
        for index, item in enumerate(ranked, start=1):
            metrics = item.metrics
            lines.append(
                f"| {index} | {metrics.alpha_id or 'unknown'} | {_fmt(metrics.fitness)} | "
                f"{_fmt(metrics.sharpe)} | {_fmt(metrics.turnover)} | {item.status} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"
