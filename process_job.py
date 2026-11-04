"""Process an attachment job without submitting BRAIN simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.job_runner import process_job
from pipeline.map_to_brain import load_default_registry


def main() -> int:
    parser = argparse.ArgumentParser(description="Process a paper attachment job in dry-run mode.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--structured-response", type=Path, help="Offline model JSON response for testing")
    args = parser.parse_args()
    result = process_job(args.manifest, registry=load_default_registry(), structured_response_path=args.structured_response)
    print(f"Processed {result['job_id']}: {result['status']}; wrote dry_run.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
