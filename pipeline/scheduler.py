"""Quota-aware simulation planning primitives.

This first version plans and validates work only. The remote BRAIN executor is
intentionally separate and will be added after the plan is reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .candidates import candidate_hash
from .schemas import AlphaCandidate


@dataclass
class SimulationBudget:
    max_submissions: int = 50
    reserve: int = 5
    remaining: int | None = None

    def available(self) -> int:
        observed = self.remaining if self.remaining is not None else self.max_submissions
        return max(0, min(self.max_submissions, observed) - self.reserve)


@dataclass
class PlannedSimulation:
    candidate_id: str
    alpha_hash: str
    action: str
    reason: str


def plan_simulations(
    candidates: list[AlphaCandidate],
    *,
    budget: SimulationBudget,
    known_hashes: set[str] | None = None,
) -> list[PlannedSimulation]:
    """Return a bounded plan; this function never contacts BRAIN."""

    known_hashes = known_hashes or set()
    plan: list[PlannedSimulation] = []
    seen: set[str] = set()
    capacity = budget.available()
    for candidate in candidates:
        alpha_hash = candidate_hash(candidate)
        if alpha_hash in known_hashes or alpha_hash in seen:
            plan.append(PlannedSimulation(candidate.candidate_id, alpha_hash, "skip", "duplicate payload"))
            continue
        if len([item for item in plan if item.action == "submit"]) >= capacity:
            plan.append(PlannedSimulation(candidate.candidate_id, alpha_hash, "hold", "simulation budget exhausted"))
            continue
        seen.add(alpha_hash)
        plan.append(PlannedSimulation(candidate.candidate_id, alpha_hash, "submit", "within dry-run budget"))
    return plan
