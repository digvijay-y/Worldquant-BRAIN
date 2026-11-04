"""Create the local directories needed by the paper-to-Alpha pipeline."""

from __future__ import annotations

from pathlib import Path


DIRECTORIES = [
    Path("research/inbox"),
    Path("research/reports"),
    Path("research/extracted"),
    Path("research/experiment_cache"),
    Path("research/index"),
]


def main() -> int:
    for directory in DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Ready: {directory}")
    print("Set OPENAI_API_KEY or MISTRAL_API_KEY outside the repository before provider runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
