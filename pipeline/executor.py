"""Safe bridge from planned candidates to the existing ACE simulation API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .dedup import CandidateCache
from .scheduler import SimulationBudget, plan_simulations
from .schemas import AlphaCandidate
from .evaluation import GateThresholds, evaluate, normalize_result


@dataclass
class ExecutionPolicy:
    dry_run: bool = True
    budget: SimulationBudget = field(default_factory=SimulationBudget)
    quota_floor: int = 5
    max_total_per_paper: int = 50


@dataclass
class ExecutionResult:
    candidate_id: str
    action: str
    status: str
    alpha_id: str = ""
    reason: str = ""
    payload: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None
    quota_headers: dict[str, Any] = field(default_factory=dict)


def _json_safe(value: Any) -> Any:
    """Convert ACE pandas/numpy results into data safe for JSON persistence."""

    if hasattr(value, "to_dict"):
        try:
            value = value.to_dict(orient="records")
        except TypeError:
            value = value.to_dict()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _evaluate_alpha(ace: Any, session: object, alpha_id: str, payload: dict[str, Any], category: str) -> dict[str, Any]:
    raw = ace.get_specified_alpha_stats(
        session,
        alpha_id,
        payload,
        check_submission=True,
        get_pnl=False,
        get_stats=False,
    )
    raw = _json_safe(raw)
    raw["category"] = category
    metrics = normalize_result(raw, category=category)
    assessment = evaluate(metrics, GateThresholds())
    metric_values = {key: value for key, value in metrics.__dict__.items() if key != "raw"}
    return {
        "status": assessment.status,
        "metrics": _json_safe(metric_values),
        "gates": [_json_safe(gate.__dict__) for gate in assessment.gates],
    }, raw


class BrainExecutor:
    """Execute only candidates explicitly allowed by the execution policy.

    The default is dry-run. Live execution delegates authentication, polling,
    Retry-After handling, and result retrieval to the project's existing
    ``ace_lib.py`` implementation.
    """

    def __init__(self, cache: CandidateCache, policy: ExecutionPolicy | None = None):
        self.cache = cache
        self.policy = policy or ExecutionPolicy()

    def hydrate_existing(self, candidates: list[AlphaCandidate], *, session: object) -> int:
        """Fetch current metrics for cached Alphas without resimulating them."""

        import ace_lib as ace

        paper_ids = {candidate.paper_id for candidate in candidates}
        hydrated = 0
        for alpha_hash, record in self.cache.records.items():
            if (
                record.get("paper_id") not in paper_ids
                or not record.get("alpha_id")
                or record.get("evaluation")
            ):
                continue
            payload = record.get("payload")
            if not isinstance(payload, dict):
                continue
            try:
                evaluation_data, raw = _evaluate_alpha(
                    ace,
                    session,
                    record["alpha_id"],
                    payload,
                    record.get("category", "unclassified"),
                )
                record["evaluation"] = evaluation_data
                record["result"] = raw
                self.cache.records[alpha_hash] = record
                hydrated += 1
            except Exception as exc:
                record["evaluation_fetch_error"] = str(exc)
                self.cache.records[alpha_hash] = record
        if hydrated:
            self.cache.save()
        return hydrated

    def run(self, candidates: list[AlphaCandidate], *, session: object | None = None) -> list[ExecutionResult]:
        known_hashes = set(self.cache.records)
        paper_ids = {candidate.paper_id for candidate in candidates}
        already_passed = any(
            record.get("paper_id") in paper_ids
            and (record.get("evaluation") or {}).get("status") == "passed"
            for record in self.cache.records.values()
        )
        if already_passed:
            return [
                ExecutionResult(
                    candidate.candidate_id,
                    "skip",
                    "skipped",
                    reason="A candidate for this paper already passed the configured gates; search is closed.",
                )
                for candidate in candidates
            ]
        used_for_papers = sum(
            1
            for record in self.cache.records.values()
            if record.get("paper_id") in paper_ids
            and record.get("status") in {"submitted", "error"}
        )
        paper_remaining = max(0, self.policy.max_total_per_paper - used_for_papers)
        effective_cap = min(self.policy.budget.max_submissions, paper_remaining)
        effective_budget = SimulationBudget(
            max_submissions=effective_cap,
            reserve=self.policy.budget.reserve,
            remaining=self.policy.budget.remaining,
        )
        planned = plan_simulations(candidates, budget=effective_budget, known_hashes=known_hashes)
        if self.policy.dry_run:
            return [
                ExecutionResult(
                    candidate_id=item.candidate_id,
                    action=item.action,
                    status="planned",
                    reason=item.reason,
                    payload=next(candidate.payload() for candidate in candidates if candidate.candidate_id == item.candidate_id),
                )
                for item in planned
            ]

        import ace_lib as ace

        session = session or ace.start_session()
        self.hydrate_existing(candidates, session=session)
        results: list[ExecutionResult] = []
        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        stop_reason = ""
        for item in planned:
            candidate = by_id[item.candidate_id]
            if stop_reason:
                results.append(
                    ExecutionResult(
                        candidate.candidate_id,
                        "hold",
                        "skipped",
                        reason=stop_reason,
                    )
                )
                continue
            if item.action != "submit":
                results.append(ExecutionResult(candidate.candidate_id, item.action, "skipped", reason=item.reason))
                continue
            if candidate.language == "PYTHON" and (
                candidate.region != "USA"
                or candidate.universe != "TOP3000"
                or candidate.neutralization != "SECTOR"
            ):
                results.append(
                    ExecutionResult(
                        candidate.candidate_id,
                        "skip",
                        "skipped",
                        reason="Python Alpha settings need a fresh dry run; only USA/TOP3000/SECTOR is enabled.",
                    )
                )
                continue
            try:
                response = ace.simulate_single_alpha(session, candidate.payload())
                alpha_id = response.get("alpha_id") if isinstance(response, dict) else None
                quota_headers = response.get("quota_headers", {}) if isinstance(response, dict) else {}
                if not alpha_id:
                    http_status = response.get("submission_http_status") if isinstance(response, dict) else None
                    details = response.get("submission_error", "") if isinstance(response, dict) else ""
                    reason = f"BRAIN returned no Alpha ID (HTTP {http_status or 'unknown'}). {details or 'Check ace.log for API details.'}"
                    self.cache.record(candidate, status="error")
                    results.append(
                        ExecutionResult(
                            candidate.candidate_id,
                            "submit",
                            "error",
                            reason=reason,
                            quota_headers=quota_headers,
                        )
                    )
                    remaining = _quota_remaining(quota_headers)
                    if remaining is not None and remaining <= self.policy.quota_floor:
                        stop_reason = f"quota safety floor reached ({remaining} remaining)"
                    continue
                # Record the Alpha ID immediately so a later metric-fetch
                # failure can never cause a duplicate simulation.
                self.cache.record(candidate, status="submitted", alpha_id=alpha_id)
                self.cache.save()
                try:
                    evaluation_data, raw = _evaluate_alpha(
                        ace,
                        session,
                        alpha_id,
                        candidate.payload(),
                        candidate.category,
                    )
                    assessment_passed = evaluation_data["status"] == "passed"
                    self.cache.record(
                        candidate,
                        status="submitted",
                        alpha_id=alpha_id,
                        evaluation=evaluation_data,
                        result=raw,
                    )
                    results.append(
                        ExecutionResult(
                            candidate.candidate_id,
                            "submit",
                            "completed",
                            alpha_id=alpha_id,
                            evaluation=evaluation_data,
                            quota_headers=quota_headers,
                        )
                    )
                    if assessment_passed:
                        stop_reason = "stopped after a candidate passed the configured gates"
                except Exception as exc:
                    reason = f"Alpha created, but result evaluation failed: {exc}"
                    results.append(
                        ExecutionResult(
                            candidate.candidate_id,
                            "submit",
                            "completed",
                            alpha_id=alpha_id,
                            reason=reason,
                            quota_headers=quota_headers,
                        )
                    )
                self.cache.save()
                remaining = _quota_remaining(quota_headers)
                if remaining is not None and remaining <= self.policy.quota_floor:
                    stop_reason = f"quota safety floor reached ({remaining} remaining)"
            except Exception as exc:  # preserve the candidate record for resumability
                self.cache.record(candidate, status="error")
                results.append(ExecutionResult(candidate.candidate_id, "submit", "error", reason=str(exc)))
        self.cache.save()
        return results


def _quota_remaining(headers: dict[str, Any]) -> int | None:
    value = next(
        (item for key, item in headers.items() if str(key).lower() == "x-ratelimit-remaining"),
        None,
    )
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
