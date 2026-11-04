"""Static candidate validation before simulation planning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import AlphaCandidate


@dataclass
class ValidationResult:
    candidate_id: str
    status: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.status == "valid"


_BANNED_LOOKAHEAD = re.compile(r"(?i)\b(lead|future|forward|lookahead|next_day|tomorrow)\b|shift\s*\(\s*-")


def validate_candidate(candidate: AlphaCandidate) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    expression = candidate.expression.strip()

    if not expression:
        errors.append("expression is empty")
    if candidate.language == "PYTHON":
        if "@alpha" not in expression or "def paper_alpha" not in expression:
            errors.append("Python Alpha must contain the documented @alpha/paper_alpha contract")
        if "data.universe" not in expression:
            warnings.append("Python Alpha does not explicitly mask data.universe")
    elif candidate.language != "FASTEXPR":
        warnings.append(f"language {candidate.language!r} is not covered by the current validator")
    if candidate.delay not in {0, 1}:
        errors.append("delay must be 0 or 1")
    if candidate.truncation <= 0 or candidate.truncation > 1:
        errors.append("truncation must be greater than 0 and no greater than 1")
    if expression.count("(") != expression.count(")"):
        errors.append("parentheses are unbalanced")
    if _BANNED_LOOKAHEAD.search(expression):
        errors.append("expression contains a possible look-ahead token")
    if "{d}" in expression and candidate.lookback is None:
        warnings.append("expression contains a lookback placeholder but candidate.lookback is unset")
    if candidate.region.strip() == "":
        errors.append("region is empty")
    if candidate.universe.strip() == "":
        errors.append("universe is empty")

    return ValidationResult(
        candidate_id=candidate.candidate_id,
        status="valid" if not errors else "invalid",
        errors=errors,
        warnings=warnings,
    )


def validate_candidates(candidates: list[AlphaCandidate]) -> tuple[list[AlphaCandidate], list[ValidationResult]]:
    results = [validate_candidate(candidate) for candidate in candidates]
    valid = [candidate for candidate, result in zip(candidates, results) if result.valid]
    return valid, results
