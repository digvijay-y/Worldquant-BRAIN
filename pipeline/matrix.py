"""Controlled expansion across regions, universes, delays, and neutralization."""

from __future__ import annotations

from dataclasses import replace

from .schemas import AlphaCandidate


def expand_candidates(
    candidates: list[AlphaCandidate],
    *,
    regions: list[str],
    universes: list[str],
    delays: list[int],
    neutralizations: list[str] | None = None,
) -> list[AlphaCandidate]:
    neutralizations = neutralizations or ["SUBINDUSTRY"]
    expanded: list[AlphaCandidate] = []
    for candidate in candidates:
        if candidate.language == "PYTHON":
            # The live Python endpoint currently accepts the USA/TOP3000
            # combination confirmed by BRAIN validation. Other region and
            # universe combinations must be verified before expansion.
            candidate_regions = [region for region in regions if region == "USA"]
            candidate_universes = [universe for universe in universes if universe == "TOP3000"]
            candidate_neutralizations = ["SECTOR"]
        else:
            candidate_regions = regions
            candidate_universes = universes
            candidate_neutralizations = neutralizations
        for region in candidate_regions:
            for universe in candidate_universes:
                for delay in delays:
                    for neutralization in candidate_neutralizations:
                        suffix = f"_{region}_{universe}_d{delay}_{neutralization}"
                        expanded.append(
                            replace(
                                candidate,
                                candidate_id=f"{candidate.candidate_id}{suffix}",
                                region=region,
                                universe=universe,
                                delay=delay,
                                neutralization=neutralization,
                                parent_candidate_id=candidate.candidate_id,
                            )
                        )
    return expanded
