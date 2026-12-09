"""Local duplicate cache for candidate payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .candidates import candidate_hash
from .schemas import AlphaCandidate


class CandidateCache:
    def __init__(
        self,
        path: str | Path,
        *,
        read_paths: list[str | Path] | None = None,
        mirror_paths: list[str | Path] | None = None,
    ):
        self.path = Path(path)
        self.write_paths = [self.path, *(Path(item) for item in (mirror_paths or []))]
        self.records: dict[str, dict[str, Any]] = {}
        for source in [*(Path(item) for item in (read_paths or [])), self.path]:
            if not source.exists():
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            for key, record in payload.items():
                current = self.records.get(key)
                # Preserve a known Alpha ID over a newer failed/empty record.
                if current and current.get("alpha_id") and not record.get("alpha_id"):
                    continue
                self.records[key] = record

    @classmethod
    def for_job(cls, job_dir: str | Path) -> "CandidateCache":
        """Use the research-wide cache and read older per-job caches."""

        directory = Path(job_dir)
        research_root = directory.parent.parent
        job_cache = directory / "candidates.json"
        history = sorted((research_root / "inbox").glob("*/candidates.json"))
        return cls(
            research_root / "candidate_cache.json",
            read_paths=history,
            mirror_paths=[job_cache],
        )

    def contains(self, candidate: AlphaCandidate) -> bool:
        return candidate_hash(candidate) in self.records

    def get(self, candidate: AlphaCandidate) -> dict[str, Any] | None:
        return self.records.get(candidate_hash(candidate))

    def record(
        self,
        candidate: AlphaCandidate,
        *,
        status: str = "generated",
        alpha_id: str = "",
        evaluation: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> str:
        key = candidate_hash(candidate)
        self.records[key] = {
            "alpha_hash": key,
            "candidate_id": candidate.candidate_id,
            "paper_id": candidate.paper_id,
            "hypothesis_id": candidate.hypothesis_id,
            "category": candidate.category,
            "alpha_id": alpha_id,
            "status": status,
            "payload": candidate.payload(),
        }
        if evaluation is not None:
            self.records[key]["evaluation"] = evaluation
        if result is not None:
            self.records[key]["result"] = result
        return key

    def save(self) -> None:
        serialized = json.dumps(self.records, indent=2, ensure_ascii=False) + "\n"
        for path in self.write_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(serialized, encoding="utf-8")
