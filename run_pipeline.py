"""Dry-run entry point for the paper-to-Alpha pipeline.

Usage:
    python run_pipeline.py path/to/paper.pdf
    python run_pipeline.py path/to/paper.pdf --output research/extracted/paper.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.dedup import CandidateCache
from pipeline.map_to_brain import load_default_registry
from pipeline.orchestrator import build_dry_run
from pipeline.scheduler import SimulationBudget


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract a traceable paper draft without submitting simulations.")
    parser.add_argument("paper", type=Path, help="PDF, HTML, Markdown, or text paper")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--cache", type=Path, default=Path("research/experiment_cache/candidates.json"))
    parser.add_argument("--region", default="USA")
    parser.add_argument("--universe", default="TOP3000")
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--budget", type=int, default=50)
    args = parser.parse_args()

    bundle = build_dry_run(
        str(args.paper),
        registry=load_default_registry(),
        cache=CandidateCache(args.cache),
        region=args.region,
        universe=args.universe,
        delay=args.delay,
        budget=SimulationBudget(max_submissions=args.budget),
    )
    rendered = json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(rendered)
    print(
        f"Extracted {len(bundle.paper.hypotheses)} hypotheses, generated "
        f"{len(bundle.candidates)} candidates; simulation mode is not enabled."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
