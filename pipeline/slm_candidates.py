"""Constrain local SLM expression proposals to verified research context."""

from __future__ import annotations

import json

from .candidates import generate_candidates
from .schemas import AlphaCandidate, BrainMapping, Hypothesis
from .validation import validate_candidate


def propose_candidate(provider, paper_id: str, hypothesis: Hypothesis, mapping: BrainMapping,
                      *, region: str, universe: str, delay: int) -> AlphaCandidate | None:
    if mapping.status != "verified" or not hypothesis.statement.strip():
        return None
    context = {
        "task": "Propose one BRAIN Fast Expression candidate for review. Use verified fields only.",
        "paper_id": paper_id,
        "hypothesis_id": hypothesis.hypothesis_id,
        "category": hypothesis.category,
        "thesis": hypothesis.statement,
        "mechanism": hypothesis.mechanism,
        "holding_horizon": hypothesis.holding_horizon,
        "verified_fields": [item.resolved for item in mapping.fields if item.status == "verified"],
        "verified_operators": [item.resolved for item in mapping.operators if item.status == "verified"],
        "settings": AlphaCandidate(candidate_id="preview", paper_id=paper_id,
                                    hypothesis_id=hypothesis.hypothesis_id, expression="",
                                    region=region, universe=universe, delay=delay).payload()["settings"],
    }
    expression = provider.propose_expression(json.dumps(context, sort_keys=True))
    if "{d}" in expression:
        return None
    proposal = Hypothesis(**{**hypothesis.__dict__, "candidate_formulas": [expression]})
    generated = generate_candidates(paper_id, proposal, mapping, region=region, universe=universe, delay=delay)
    if not generated:
        return None
    candidate = generated[0]
    candidate.candidate_id = f"{hypothesis.hypothesis_id}_slm"
    return candidate if validate_candidate(candidate).valid else None
