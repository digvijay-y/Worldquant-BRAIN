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
        for region in regions:
            for universe in universes:
                for delay in delays:
                    for neutralization in neutralizations:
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
