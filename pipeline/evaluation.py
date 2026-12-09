"""Deterministic normalization and submission-gate evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


@dataclass
class GateThresholds:
    """Research targets; actual BRAIN checks remain authoritative.

    Keep these configurable because thresholds can vary by delay, region,
    universe, Alpha type, and future platform policy.
    """

    min_fitness: float = 1.0
    min_sharpe: float = 2.0
    min_turnover: float = 0.01
    max_turnover: float = 0.70
    max_weight: float = 0.10
    max_self_correlation: float = 0.70


@dataclass
class NormalizedMetrics:
    alpha_id: str
    region: str = ""
    category: str = "unclassified"
    universe: str = ""
    delay: int | None = None
    fitness: float | None = None
    sharpe: float | None = None
    returns: float | None = None
    turnover: float | None = None
    margin: float | None = None
    drawdown: float | None = None
    max_weight: float | None = None
    self_correlation: float | None = None
    sub_universe_sharpe: float | None = None
    realization_horizon: float | None = None
    selection_split: str = "unknown"
    platform_checks: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateResult:
    name: str
    status: str
    reason: str


@dataclass
class Evaluation:
    metrics: NormalizedMetrics
    gates: list[GateResult]
    status: str

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _first(source: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in source:
            return source[key]
    return None


def _records(value: Any) -> list[dict[str, Any]]:
    if hasattr(value, "to_dict"):
        try:
            value = value.to_dict(orient="records")
        except TypeError:
            value = value.to_dict()
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def normalize_result(result: dict[str, Any], *, category: str = "unclassified") -> NormalizedMetrics:
    """Normalize common ACE/BRAIN result shapes without changing raw data."""

    train = _records(result.get("train"))
    stats_value = result.get("is_stats")
    if stats_value is None:
        stats_value = result.get("is")
    if stats_value is None:
        stats_value = result.get("stats")
    stats_records = _records(stats_value)
    stats = train[0] if train else (stats_records[0] if stats_records else {})
    selection_split = "train" if train else "is_summary" if stats else "unknown"
    simulation = result.get("simulate_data") or {}
    settings = simulation.get("settings", {}) if isinstance(simulation, dict) else {}
    alpha_id = str(result.get("alpha_id") or stats.get("alpha_id") or "")
    return NormalizedMetrics(
        alpha_id=alpha_id,
        region=str(settings.get("region", result.get("region", ""))),
        category=category,
        universe=str(settings.get("universe", result.get("universe", ""))),
        delay=settings.get("delay", result.get("delay")),
        fitness=_number(_first(stats, "fitness", "Fitness")),
        sharpe=_number(_first(stats, "sharpe", "Sharpe")),
        returns=_number(_first(stats, "returns", "Returns", "return")),
        turnover=_number(_first(stats, "turnover", "Turnover")),
        margin=_number(_first(stats, "margin", "Margin")),
        drawdown=_number(_first(stats, "drawdown", "Drawdown")),
        max_weight=_number(_first(stats, "maxWeight", "max_weight", "Max Weight")),
        self_correlation=_number(_first(stats, "selfCorrelation", "self_correlation")),
        sub_universe_sharpe=_number(_first(stats, "subUniverseSharpe", "sub_universe_sharpe")),
        realization_horizon=_number(_first(stats, "realizationHorizon", "realization_horizon")),
        selection_split=selection_split,
        platform_checks=_records(result.get("is_tests")),
        raw=result,
    )


def _minimum(name: str, value: float | None, threshold: float) -> GateResult:
    if value is None:
        return GateResult(name, "unknown", "metric not available")
    return GateResult(name, "pass" if value >= threshold else "fail", f"{value:g} >= {threshold:g}")


def evaluate(metrics: NormalizedMetrics, thresholds: GateThresholds | None = None) -> Evaluation:
    thresholds = thresholds or GateThresholds()
    if metrics.selection_split != "train":
        gates = [
            GateResult("fitness", "unknown", "training split metrics are required for candidate selection"),
            GateResult("sharpe", "unknown", "training split metrics are required for candidate selection"),
        ]
    else:
        gates = [
            _minimum("fitness", metrics.fitness, thresholds.min_fitness),
            _minimum("sharpe", metrics.sharpe, thresholds.min_sharpe),
        ]
    if metrics.turnover is None:
        gates.append(GateResult("turnover", "unknown", "metric not available"))
    else:
        gates.append(
            GateResult(
                "turnover",
                "pass" if thresholds.min_turnover < metrics.turnover < thresholds.max_turnover else "fail",
                f"{thresholds.min_turnover:g} < {metrics.turnover:g} < {thresholds.max_turnover:g}",
            )
        )
    if metrics.max_weight is not None:
        gates.append(
            GateResult(
                "max_weight",
                "pass" if metrics.max_weight < thresholds.max_weight else "fail",
                f"{metrics.max_weight:g} < {thresholds.max_weight:g}",
            )
        )
    if metrics.self_correlation is not None:
        gates.append(
            GateResult(
                "self_correlation",
                "pass" if metrics.self_correlation < thresholds.max_self_correlation else "fail",
                f"{metrics.self_correlation:g} < {thresholds.max_self_correlation:g}",
            )
        )
    failed_checks = []
    unknown_checks = []
    for check in metrics.platform_checks:
        raw_value = _first(check, "result", "status", "value", "passed")
        value = str(raw_value if raw_value is not None else "").strip().lower()
        name = str(_first(check, "name", "test", "check") or "platform check")
        if value in {"fail", "failed", "false", "not passed"}:
            failed_checks.append(name)
        elif value not in {"pass", "passed", "true", "success"}:
            unknown_checks.append(name)
    if failed_checks:
        gates.append(GateResult("platform_checks", "fail", ", ".join(failed_checks)))
    elif unknown_checks or not metrics.platform_checks:
        gates.append(
            GateResult(
                "platform_checks",
                "unknown",
                ", ".join(unknown_checks) if unknown_checks else "BRAIN platform check results unavailable",
            )
        )
    else:
        gates.append(GateResult("platform_checks", "pass", f"{len(metrics.platform_checks)} checks passed"))

    statuses = {gate.status for gate in gates}
    status = "passed" if statuses == {"pass"} else "rejected" if "fail" in statuses else "needs_review"
    return Evaluation(metrics=metrics, gates=gates, status=status)


def rank_evaluations(evaluations: list[Evaluation]) -> list[Evaluation]:
    """Rank passing evaluations by fitness, Sharpe, turnover, and drawdown."""

    def score(item: Evaluation) -> tuple[float, float, float, float]:
        metrics = item.metrics
        return (
            metrics.fitness if metrics.fitness is not None else float("-inf"),
            metrics.sharpe if metrics.sharpe is not None else float("-inf"),
            -(metrics.turnover if metrics.turnover is not None else float("inf")),
            -(metrics.drawdown if metrics.drawdown is not None else float("inf")),
        )

    return sorted((item for item in evaluations if item.passed), key=score, reverse=True)
