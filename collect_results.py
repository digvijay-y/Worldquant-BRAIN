"""Collect and report live BRAIN results for an executed job."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from pipeline.ace_results import collect_live_results
from pipeline.aggregate import render_aggregate_report
from pipeline.live_guard import LiveExecutionDenied, require_live_confirmation
from pipeline.result_store import ResultStore
from pipeline.schemas import AlphaCandidate


def _candidate_from_dict(payload: dict) -> AlphaCandidate:
    allowed = {field.name for field in fields(AlphaCandidate)}
    return AlphaCandidate(**{key: value for key, value in payload.items() if key in allowed})


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect live BRAIN metrics and render the final report.")
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()

    if not args.live:
        print("Live result collection is disabled. Use --live --confirm with BRAIN_ENABLE_LIVE=1.")
        return 2
    try:
        require_live_confirmation(live_flag=True, confirm_flag=args.confirm)
    except LiveExecutionDenied as exc:
        print(f"Live result collection blocked: {exc}")
        return 2

    dry_run = json.loads((args.job_dir / "dry_run.json").read_text(encoding="utf-8"))
    execution = json.loads((args.job_dir / "execution_results.json").read_text(encoding="utf-8"))
    candidates = [_candidate_from_dict(item) for item in dry_run.get("candidates", [])]
    alpha_ids = {item["candidate_id"]: item["alpha_id"] for item in execution if item.get("alpha_id")}
    raw_results = collect_live_results(candidates, alpha_ids)
    ResultStore(args.job_dir / "raw_results.json").replace_all(raw_results)
    report = render_aggregate_report(raw_results, title=f"Alpha report — {dry_run.get('job_id', args.job_dir.name)}")
    (args.job_dir / "final_report.md").write_text(report, encoding="utf-8")
    print(f"Collected {len(raw_results)} result(s); wrote final_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
