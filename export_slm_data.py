"""Export curated SFT data from BRAIN results; does not train a model."""

from __future__ import annotations

import argparse

from pipeline.slm_training import export_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", default="research")
    parser.add_argument("--output-dir", default="research/slm_training")
    args = parser.parse_args()
    counts = export_splits(args.research_root, args.output_dir)
    print(f"Curated examples: {counts['train']} train, {counts['validation']} validation")
    if not counts["train"] or not counts["validation"]:
        print("Insufficient independent evaluated papers to fine-tune and validate an SLM.")


if __name__ == "__main__":
    main()
