"""ACE-backed result retrieval, kept separate from candidate generation."""

from __future__ import annotations

from typing import Any

from .schemas import AlphaCandidate


def collect_live_results(
    candidates: list[AlphaCandidate],
    alpha_ids: dict[str, str],
    *,
    session: object | None = None,
    check_submission: bool = True,
    check_self_corr: bool = True,
    get_pnl: bool = False,
    get_stats: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve results for completed candidates through the existing ACE API.

    This function is intentionally not called by any dry-run command. It
    requires authenticated BRAIN credentials through the existing ACE flow.
    """

    import ace_lib as ace

    session = session or ace.start_session()
    results: list[dict[str, Any]] = []
    for candidate in candidates:
        alpha_id = alpha_ids.get(candidate.candidate_id, "")
        if not alpha_id:
            continue
        result = ace.get_specified_alpha_stats(
            session,
            alpha_id,
            candidate.payload(),
            get_pnl=get_pnl,
            get_stats=get_stats,
            check_submission=check_submission,
            check_self_corr=check_self_corr,
        )
        result["candidate_id"] = candidate.candidate_id
        result["category"] = candidate.category
        result["region"] = candidate.region
        results.append(result)
    return results
