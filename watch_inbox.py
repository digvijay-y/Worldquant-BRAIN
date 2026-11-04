"""Process new paper jobs from an inbox.

Default behavior is one safe dry-run pass. Use --interval for a long-running
worker; it still never submits live BRAIN simulations.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pipeline.job_runner import process_job
from pipeline.map_to_brain import load_default_registry


def process_once(inbox: Path, structured_response: Path | None = None) -> int:
    count = 0
    for manifest in sorted(inbox.rglob("job.json")):
        if (manifest.parent / "dry_run.json").exists():
            continue
        process_job(manifest, registry=load_default_registry(), structured_response_path=structured_response)
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Process new paper attachment jobs safely.")
    parser.add_argument("inbox", type=Path)
    parser.add_argument("--interval", type=int, default=0, help="Repeat every N seconds; 0 means one pass")
    parser.add_argument("--structured-response", type=Path, help="Offline response used for testing")
    args = parser.parse_args()

    while True:
        processed = process_once(args.inbox, args.structured_response)
        print(f"Processed {processed} new job(s); live simulation remains disabled.")
        if args.interval <= 0:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
