"""Bounded, train-metric-only follow-up variants for Alpha search."""

from __future__ import annotations

from dataclasses import replace

from .candidates import candidate_hash
from .dedup import CandidateCache
from .schemas import AlphaCandidate


FOLLOWUP_SIGNAL_FLOOR = 0.5
MAX_FOLLOWUP_VARIANTS = 24


def generate_followup_candidates(
    candidates: list[AlphaCandidate],
    cache: CandidateCache,
    *,
    signal_floor: float = FOLLOWUP_SIGNAL_FLOOR,
    max_variants: int = MAX_FOLLOWUP_VARIANTS,
) -> tuple[list[AlphaCandidate], float | None]:
    """Tune decay/truncation around the strongest training-split candidates.

    This does not inspect test/holdout metrics. It stops expanding when no
    positive training signal reaches ``signal_floor``.
    """

    scored: list[tuple[float, AlphaCandidate]] = []
    paper_ids = {candidate.paper_id for candidate in candidates}
    if any(
        record.get("paper_id") in paper_ids
        and (record.get("evaluation") or {}).get("status") == "passed"
        for record in cache.records.values()
    ):
        return [], None
    for candidate in candidates:
        record = cache.records.get(candidate_hash(candidate)) or {}
        evaluation = record.get("evaluation") or {}
        metrics = evaluation.get("metrics") or {}
        if metrics.get("selection_split") != "train":
            continue
        try:
            sharpe = float(metrics.get("sharpe"))
        except (TypeError, ValueError):
            continue
        scored.append((sharpe, candidate))

    if not scored:
        return [], None
    best_sharpe = max(score for score, _ in scored)
    if best_sharpe < signal_floor:
        return [], best_sharpe

    variants: list[AlphaCandidate] = []
    seen: set[str] = set(cache.records)
    for _, parent in sorted(scored, key=lambda item: item[0], reverse=True):
        settings = [("decay", value) for value in (3, 6, 10, 20, 30) if value != parent.decay]
        settings.extend(
            ("truncation", value)
            for value in (0.02, 0.05, 0.1)
            if value != parent.truncation
        )
        for name, value in settings:
            candidate = replace(
                parent,
                candidate_id=f"{parent.candidate_id}_opt_{name}_{str(value).replace('.', '_')}",
                **{name: value},
                parent_candidate_id=parent.candidate_id,
            )
            alpha_hash = candidate_hash(candidate)
            if alpha_hash in seen:
                continue
            seen.add(alpha_hash)
            variants.append(candidate)
            if len(variants) >= max_variants:
                return variants, best_sharpe
    return variants, best_sharpe
