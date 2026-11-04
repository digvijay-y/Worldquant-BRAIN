"""Map extracted paper concepts to verified BRAIN registry entries."""

from __future__ import annotations

import re
from pathlib import Path

from .brain_registry import BrainRegistry
from .schemas import BrainMapping, Hypothesis, MappingItem


OPERATOR_TOKEN = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]*)\s*\(")


def _field_requests(hypothesis: Hypothesis) -> list[str]:
    if hypothesis.required_inputs:
        return hypothesis.required_inputs
    return []


def map_hypothesis(
    paper_id: str,
    hypothesis: Hypothesis,
    registry: BrainRegistry,
) -> BrainMapping:
    fields: list[MappingItem] = []
    for requested in _field_requests(hypothesis):
        entry = registry.resolve_field(requested)
        fields.append(
            MappingItem(
                requested=requested,
                resolved=entry.name if entry else "",
                status="verified" if entry else "unmappable",
                rationale=entry.notes if entry else "No exact or alias match in the verified field registry.",
                source=entry.source if entry else "",
            )
        )

    formulas = " ".join(hypothesis.candidate_formulas)
    operators: list[MappingItem] = []
    for requested in OPERATOR_TOKEN.findall(formulas):
        entry = registry.resolve_operator(requested)
        operators.append(
            MappingItem(
                requested=requested,
                resolved=entry.name if entry else "",
                status="verified" if entry else "unmappable",
                rationale=entry.notes if entry else "No exact or alias match in the verified operator registry.",
                source=entry.source if entry else "",
            )
        )

    statuses = [item.status for item in (*fields, *operators)]
    status = "verified" if statuses and all(value == "verified" for value in statuses) else "needs_review"
    if not statuses:
        status = "needs_review"
    return BrainMapping(
        paper_id=paper_id,
        hypothesis_id=hypothesis.hypothesis_id,
        fields=fields,
        operators=operators,
        status=status,
    )


def map_paper(paper, registry: BrainRegistry) -> list[BrainMapping]:
    return [map_hypothesis(paper.paper_id, hypothesis, registry) for hypothesis in paper.hypotheses]


def load_default_registry() -> BrainRegistry:
    path = Path(__file__).with_name("registries") / "default_registry.json"
    return BrainRegistry.from_json(path)
