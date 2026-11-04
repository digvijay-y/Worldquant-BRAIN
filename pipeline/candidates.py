"""Constrained Fast Expression candidate generation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace

from .schemas import AlphaCandidate, BrainMapping, Hypothesis


LOOKBACKS = (5, 10, 21, 63)


def canonical_payload(candidate: AlphaCandidate) -> str:
    return json.dumps(candidate.payload(), sort_keys=True, separators=(",", ":"))


def candidate_hash(candidate: AlphaCandidate) -> str:
    return hashlib.sha256(canonical_payload(candidate).encode("utf-8")).hexdigest()


def _field_names(mapping: BrainMapping) -> list[str]:
    return [item.resolved for item in mapping.fields if item.status == "verified" and item.resolved]


def _operator_names(mapping: BrainMapping) -> set[str]:
    return {item.resolved for item in mapping.operators if item.status == "verified" and item.resolved}


def _formula_is_safe(formula: str, mapping: BrainMapping) -> bool:
    if not formula:
        return False
    fields = set(_field_names(mapping))
    operators = _operator_names(mapping)
    tokens = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", formula))
    unknown = {
        token
        for token in tokens
        if token not in fields
        and token not in operators
        and token != "d"
        and token not in {"true", "false"}
        and not token.isdigit()
    }
    return not unknown


def generate_candidates(
    paper_id: str,
    hypothesis: Hypothesis,
    mapping: BrainMapping,
    *,
    region: str = "USA",
    universe: str = "TOP3000",
    delay: int = 1,
    neutralization: str = "SUBINDUSTRY",
    lookbacks: tuple[int, ...] = LOOKBACKS,
) -> list[AlphaCandidate]:
    """Generate a small, deterministic family from verified paper formulas.

    This function intentionally refuses formulas with unresolved tokens. More
    expressive templates can be added after the registry and evaluator grow.
    """

    results: list[AlphaCandidate] = []
    for formula_index, formula in enumerate(hypothesis.candidate_formulas):
        if not _formula_is_safe(formula, mapping):
            continue
        base_id = f"{hypothesis.hypothesis_id}_f{formula_index:03d}"
        base = AlphaCandidate(
            candidate_id=base_id,
            paper_id=paper_id,
            hypothesis_id=hypothesis.hypothesis_id,
            expression=formula,
            region=region,
            universe=universe,
            delay=delay,
            neutralization=neutralization,
            category=hypothesis.category,
            provenance=hypothesis.provenance,
        )
        results.append(base)
        for lookback in lookbacks:
            expression = formula.replace("{d}", str(lookback))
            if expression == formula:
                continue
            results.append(
                replace(
                    base,
                    candidate_id=f"{base_id}_d{lookback}",
                    expression=expression,
                    lookback=lookback,
                    parent_candidate_id=base_id,
                )
            )
    return results
