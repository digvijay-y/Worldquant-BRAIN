"""Build a local retrieval index over the project's documentation."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.retrieval import build_index, save_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Index local HTML/Markdown/text research documents.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [path for path in args.directory.rglob("*") if path.is_file() and path.suffix.lower() in {".html", ".htm", ".md", ".markdown", ".txt"}]
    index = build_index(paths)
    save_index(index, args.output)
    print(f"Indexed {len(paths)} documents into {len(index)} chunks: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
