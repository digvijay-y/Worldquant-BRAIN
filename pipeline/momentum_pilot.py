"""Prepare a small Fast Expression pilot from the saved momentum paper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dedup import CandidateCache
from .scheduler import SimulationBudget, plan_simulations
from .schemas import AlphaCandidate
from .validation import validate_candidates


# Prioritize the 12- and 6-month formation windows emphasized in the paper.
LOOKBACKS = (252, 126, 63, 189)


def verify_live_inputs(session: object) -> dict[str, Any]:
    """Read the current BRAIN catalog; use no simulation quota."""
    import ace_lib as ace

    fields = ace.get_datafields(session, region="USA", universe="TOP3000", delay=1,
                                data_type="MATRIX", search="returns")
    operators = ace.get_operators(session)
    if "id" not in fields.columns or "name" not in operators.columns:
        raise RuntimeError("BRAIN catalog response lacks field ID or operator name columns.")
    matching = fields.loc[fields["id"].astype(str).eq("returns")]
    found_operators = set(operators["name"].astype(str))
    missing = {"rank", "ts_mean"} - found_operators
    if matching.empty or missing:
        raise RuntimeError(
            "Live catalog did not verify required inputs: "
            + ("returns field; " if matching.empty else "")
            + ("operators " + ", ".join(sorted(missing)) if missing else "")
        )
    row = matching.iloc[0].to_dict()
    # Retain only research metadata; no session, account, or raw API response.
    return {
        "field": "returns", "operators": ["rank", "ts_mean"],
        "region": "USA", "universe": "TOP3000", "delay": 1,
        "field_description": str(row.get("description", "")),
        "field_coverage": row.get("coverage"),
        "field_date_start": row.get("startDate") or row.get("start_date"),
        "field_date_end": row.get("endDate") or row.get("end_date"),
    }


def prepare_pilot(source: str | Path, destination: str | Path,
                  *, live_catalog: dict[str, Any]) -> dict[str, Any]:
    source_path = Path(source)
    saved = json.loads(source_path.read_text(encoding="utf-8"))
    paper = saved["paper"]
    hypothesis = next((item for item in paper["hypotheses"]
                       if item["hypothesis_id"].endswith("_h001")), None)
    if not hypothesis:
        raise ValueError("Saved paper has no primary momentum hypothesis.")
    if (live_catalog.get("field") != "returns"
            or set(live_catalog.get("operators", [])) != {"rank", "ts_mean"}
            or (live_catalog.get("region"), live_catalog.get("universe"), live_catalog.get("delay"))
            != ("USA", "TOP3000", 1)):
        raise ValueError("Current BRAIN catalog verification is required for USA/TOP3000/Delay 1.")
    candidates = [
        AlphaCandidate(
            candidate_id=f"{hypothesis['hypothesis_id']}_fastexpr_mean_{lookback}",
            paper_id=paper["paper_id"], hypothesis_id=hypothesis["hypothesis_id"],
            expression=f"rank(ts_mean(returns, {lookback}))",
            language="FASTEXPR", region="USA", universe="TOP3000", delay=1,
            decay=15, neutralization="SECTOR", truncation=0.08,
            lookback=lookback, category="momentum",
        )
        for lookback in LOOKBACKS
    ]
    valid, checks = validate_candidates(candidates)
    if len(valid) != len(candidates):
        raise ValueError("Static validation rejected a momentum pilot candidate.")
    output_path = Path(destination)
    cache = CandidateCache.for_job(output_path.parent)
    plan = plan_simulations(valid, budget=SimulationBudget(max_submissions=4, reserve=0),
                            known_hashes=set(cache.records))
    result = {
        "pipeline_version": 3,
        "job_id": output_path.parent.name,
        "paper": paper,
        "mappings": [{"hypothesis_id": hypothesis["hypothesis_id"],
                      "fields": [{"requested": "Daily stock returns", "resolved": "returns", "status": "verified_live"}],
                      "operators": [{"resolved": name, "status": "verified_live"} for name in ("rank", "ts_mean")]}],
        "candidates": [candidate.to_dict() for candidate in valid],
        "fast_expression_candidates": [candidate.to_dict() for candidate in valid],
        "python_alpha_candidates": [],
        "validation": [check.__dict__ for check in checks],
        "simulation_plan": [item.__dict__ for item in plan],
        "status": "dry_run_ready",
        "research_design": {
            "thesis": hypothesis["statement"],
            "expected_holding_horizon": hypothesis.get("holding_horizon", ""),
            "field_rationale": "Mean daily returns are a fixed-window, arithmetic proxy for formation-period returns; cross-sectional rank removes the constant 1/window scaling.",
            "replication_limit": "This is a daily-updated formation-lookback screen. It does not implement monthly decile rebalancing, overlapping 3- to 12-month holdings, or the optional one-week formation-to-holding gap used in the paper.",
            "screening_order": "Test the 252- and 126-day formation windows first, then review training metrics before spending quota on 63 and 189 days.",
            "related_field_overlap": "The earlier Python close-price momentum proxies overlap conceptually; this pilot uses only the returns field.",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1,
                         "neutralization": "SECTOR", "decay": 15, "truncation": 0.08},
            "live_catalog": live_catalog,
            "date_coverage_note": "Check field date coverage in the BRAIN Data page if the API omits start/end dates.",
            "next_hypothesis": "If no training signal reaches the 0.50 Sharpe floor, stop this family and research a distinct mechanism.",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
                           encoding="utf-8")
    return result
