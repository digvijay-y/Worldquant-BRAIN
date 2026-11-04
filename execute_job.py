"""Execute a prepared job, with dry-run as the default."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from pipeline.dedup import CandidateCache
from pipeline.executor import BrainExecutor, ExecutionPolicy
from pipeline.live_guard import LiveExecutionDenied, require_live_confirmation
from pipeline.schemas import AlphaCandidate
from pipeline.scheduler import SimulationBudget


def _candidate_from_dict(payload: dict) -> AlphaCandidate:
    allowed = {field.name for field in fields(AlphaCandidate)}
    return AlphaCandidate(**{key: value for key, value in payload.items() if key in allowed})


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute or inspect a prepared paper job.")
    parser.add_argument("dry_run_json", type=Path)
    parser.add_argument("--live", action="store_true", help="Request live BRAIN execution")
    parser.add_argument("--confirm", action="store_true", help="Confirm quota-consuming execution")
    args = parser.parse_args()

    payload = json.loads(args.dry_run_json.read_text(encoding="utf-8"))
    candidates = [_candidate_from_dict(item) for item in payload.get("candidates", [])]
    cache = CandidateCache(args.dry_run_json.parent / "candidates.json")
    budget = SimulationBudget(max_submissions=len(candidates))

    if args.live:
        try:
            require_live_confirmation(live_flag=True, confirm_flag=args.confirm)
        except LiveExecutionDenied as exc:
            print(f"Live execution blocked: {exc}")
            return 2
    executor = BrainExecutor(cache, ExecutionPolicy(dry_run=not args.live, budget=budget))
    results = executor.run(candidates)
    output_path = args.dry_run_json.parent / "execution_results.json"
    output_path.write_text(
        json.dumps([result.__dict__ for result in results], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output_path}; live={args.live}; candidates={len(candidates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
