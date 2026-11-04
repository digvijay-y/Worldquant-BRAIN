"""Process received paper jobs in dry-run mode."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.job_runner import process_job
from pipeline.map_to_brain import load_default_registry


def main() -> int:
    parser = argparse.ArgumentParser(description="Process all attachment jobs that are not complete.")
    parser.add_argument("inbox", type=Path)
    parser.add_argument("--structured-response", type=Path, help="Offline response used for every job")
    args = parser.parse_args()

    manifests = sorted(args.inbox.rglob("job.json"))
    processed = 0
    for manifest in manifests:
        if (manifest.parent / "dry_run.json").exists():
            continue
        process_job(manifest, registry=load_default_registry(), structured_response_path=args.structured_response)
        processed += 1
    print(f"Processed {processed} job(s); live simulation remains disabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
