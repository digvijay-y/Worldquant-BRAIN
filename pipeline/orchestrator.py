"""End-to-end dry-run orchestration for one paper."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .brain_registry import BrainRegistry
from .candidates import generate_candidates
from .dedup import CandidateCache
from .extract_paper import extract_paper
from .map_to_brain import map_hypothesis
from .scheduler import SimulationBudget, plan_simulations
from .schemas import AlphaCandidate, BrainMapping, PaperRecord


@dataclass
class DryRunBundle:
    paper: PaperRecord
    mappings: list[BrainMapping]
    candidates: list[AlphaCandidate]
    simulation_plan: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper": self.paper.to_dict(),
            "mappings": [mapping.to_dict() for mapping in self.mappings],
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "simulation_plan": self.simulation_plan,
        }


def build_dry_run(
    paper_path: str,
    *,
    registry: BrainRegistry,
    cache: CandidateCache,
    region: str = "USA",
    universe: str = "TOP3000",
    delay: int = 1,
    budget: SimulationBudget | None = None,
) -> DryRunBundle:
    paper = extract_paper(paper_path)
    mappings: list[BrainMapping] = []
    candidates: list[AlphaCandidate] = []
    for hypothesis in paper.hypotheses:
        mapping = map_hypothesis(paper.paper_id, hypothesis, registry)
        mappings.append(mapping)
        candidates.extend(
            generate_candidates(
                paper.paper_id,
                hypothesis,
                mapping,
                region=region,
                universe=universe,
                delay=delay,
            )
        )

    planned = plan_simulations(candidates, budget=budget or SimulationBudget(), known_hashes=set(cache.records))
    return DryRunBundle(
        paper=paper,
        mappings=mappings,
        candidates=candidates,
        simulation_plan=[asdict(item) for item in planned],
    )
