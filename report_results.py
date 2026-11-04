"""Render normalized or ACE-style result JSON as a Markdown report.

Usage:
    python report_results.py results.json --output report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.evaluation import evaluate, normalize_result
from pipeline.report import render_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate stored Alpha results and render Markdown.")
    parser.add_argument("results", type=Path, help="JSON list or object containing a results list")
    parser.add_argument("--output", type=Path, required=True, help="Markdown output path")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    raw_results = payload.get("results", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_results, list):
        raise ValueError("Results JSON must be a list or an object with a results list.")

    evaluations = []
    for result in raw_results:
        if not isinstance(result, dict):
            continue
        category = str(result.get("category", "unclassified"))
        evaluations.append(evaluate(normalize_result(result, category=category)))

    markdown = render_markdown(evaluations, title=args.results.stem, top_k=args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"Wrote {args.output} ({len(evaluations)} evaluations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
