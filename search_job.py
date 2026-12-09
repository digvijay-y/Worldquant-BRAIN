"""Run a bounded, resumable Alpha search over one prepared dry-run job."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from pipeline.candidates import candidate_hash
from pipeline.dedup import CandidateCache
from pipeline.executor import BrainExecutor, ExecutionPolicy
from pipeline.live_guard import require_live_confirmation
from pipeline.optimizer import generate_followup_candidates
from pipeline.scheduler import SimulationBudget
from pipeline.schemas import AlphaCandidate
from pipeline.validation import validate_candidates


def search(job_path: Path, *, live: bool, max_attempts: int, max_cycles: int) -> dict:
    if max_attempts < 1 or max_attempts > 50 or max_cycles < 1 or max_cycles > 10:
        raise ValueError("max-attempts must be 1..50 and max-cycles must be 1..10")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(AlphaCandidate)}
    candidates = [AlphaCandidate(**{key: value for key, value in row.items() if key in allowed})
                  for row in job.get("candidates", [])]
    candidates, checks = validate_candidates(candidates)
    if not candidates:
        raise ValueError("Prepared job has no valid candidates")
    cache = CandidateCache.for_job(job_path.parent)
    executor = BrainExecutor(cache, ExecutionPolicy(dry_run=not live,
        budget=SimulationBudget(max_submissions=max_attempts, reserve=0)))
    session = None
    if live:
        import ace_lib as ace
        session = ace.start_session()
        executor.hydrate_existing(candidates, session=session)
    attempts = 0
    cycles = []
    stop_reason = "cycle limit reached"
    for _ in range(max_cycles):
        if attempts >= max_attempts:
            stop_reason = "attempt budget exhausted"
            break
        if candidates and all(candidate_hash(candidate) in cache.records for candidate in candidates):
            followups, score = generate_followup_candidates(candidates, cache)
            followups, _ = validate_candidates(followups)
            if not followups:
                stop_reason = "no justified new variants" if score is not None else "no training metrics available"
                break
            candidates.extend(followups)
            job["candidates"].extend(item.to_dict() for item in followups)
            job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        executor.policy.budget = SimulationBudget(max_submissions=max_attempts - attempts, reserve=0)
        results = executor.run(candidates, session=session)
        cycles.append([item.__dict__ for item in results])
        cycle_attempts = sum(item.action == "submit" and item.status != "planned" for item in results)
        attempts += cycle_attempts
        if not live:
            stop_reason = "dry-run plan complete"
            break
        if any(item.evaluation and item.evaluation.get("status") == "passed" for item in results):
            stop_reason = "candidate passed configured research gates"
            break
        if any("quota safety floor" in item.reason for item in results):
            stop_reason = "quota safety floor reached"
            break
        if not cycle_attempts:
            stop_reason = "no simulation attempted"
            break
    report = {"job": str(job_path), "live": live, "attempts": attempts,
              "stop_reason": stop_reason, "validation": [item.__dict__ for item in checks], "cycles": cycles}
    (job_path.parent / "search_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dry_run_json", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--max-cycles", type=int, default=3)
    args = parser.parse_args()
    if args.live:
        require_live_confirmation(live_flag=True, confirm_flag=args.confirm)
    report = search(args.dry_run_json, live=args.live,
                    max_attempts=args.max_attempts, max_cycles=args.max_cycles)
    print(f"{report['stop_reason']}; {report['attempts']} simulation attempt(s)")


if __name__ == "__main__":
    main()
