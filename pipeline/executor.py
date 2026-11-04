"""Safe bridge from planned candidates to the existing ACE simulation API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .dedup import CandidateCache
from .scheduler import SimulationBudget, plan_simulations
from .schemas import AlphaCandidate


@dataclass
class ExecutionPolicy:
    dry_run: bool = True
    budget: SimulationBudget = field(default_factory=SimulationBudget)


@dataclass
class ExecutionResult:
    candidate_id: str
    action: str
    status: str
    alpha_id: str = ""
    reason: str = ""
    payload: dict[str, Any] | None = None


class BrainExecutor:
    """Execute only candidates explicitly allowed by the execution policy.

    The default is dry-run. Live execution delegates authentication, polling,
    Retry-After handling, and result retrieval to the project's existing
    ``ace_lib.py`` implementation.
    """

    def __init__(self, cache: CandidateCache, policy: ExecutionPolicy | None = None):
        self.cache = cache
        self.policy = policy or ExecutionPolicy()

    def run(self, candidates: list[AlphaCandidate], *, session: object | None = None) -> list[ExecutionResult]:
        known_hashes = set(self.cache.records)
        planned = plan_simulations(candidates, budget=self.policy.budget, known_hashes=known_hashes)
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
        results: list[ExecutionResult] = []
        by_id = {candidate.candidate_id: candidate for candidate in candidates}
        for item in planned:
            candidate = by_id[item.candidate_id]
            if item.action != "submit":
                results.append(ExecutionResult(candidate.candidate_id, item.action, "skipped", reason=item.reason))
                continue
            try:
                response = ace.simulate_single_alpha(session, candidate.payload())
                alpha_id = response.get("alpha_id", "")
                self.cache.record(candidate, status="submitted", alpha_id=alpha_id)
                results.append(ExecutionResult(candidate.candidate_id, "submit", "completed", alpha_id=alpha_id))
            except Exception as exc:  # preserve the candidate record for resumability
                self.cache.record(candidate, status="error")
                results.append(ExecutionResult(candidate.candidate_id, "submit", "error", reason=str(exc)))
        self.cache.save()
        return results
