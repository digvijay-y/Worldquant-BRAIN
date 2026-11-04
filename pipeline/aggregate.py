"""Evaluate and aggregate raw results by region and category."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .evaluation import Evaluation, GateThresholds, evaluate, normalize_result
from .report import render_markdown


def evaluate_results(
    raw_results: list[dict[str, Any]],
    *,
    thresholds: GateThresholds | None = None,
) -> list[Evaluation]:
    evaluations: list[Evaluation] = []
    for raw in raw_results:
        evaluations.append(
            evaluate(
                normalize_result(raw, category=str(raw.get("category", "unclassified"))),
                thresholds,
            )
        )
    return evaluations


def summarize_groups(evaluations: list[Evaluation]) -> dict[tuple[str, str], dict[str, int]]:
    summary: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "rejected": 0, "needs_review": 0})
    for evaluation in evaluations:
        key = (evaluation.metrics.region or "unknown", evaluation.metrics.category)
        summary[key]["total"] += 1
        summary[key][evaluation.status] += 1
    return dict(summary)


def render_aggregate_report(
    raw_results: list[dict[str, Any]],
    *,
    title: str = "Alpha Research Report",
    top_k: int = 5,
    thresholds: GateThresholds | None = None,
) -> str:
    evaluations = evaluate_results(raw_results, thresholds=thresholds)
    return render_markdown(evaluations, title=title, top_k=top_k)
