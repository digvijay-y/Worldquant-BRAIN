"""Local duplicate cache for candidate payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .candidates import candidate_hash
from .schemas import AlphaCandidate


class CandidateCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            self.records = json.loads(self.path.read_text(encoding="utf-8"))

    def contains(self, candidate: AlphaCandidate) -> bool:
        return candidate_hash(candidate) in self.records

    def get(self, candidate: AlphaCandidate) -> dict[str, Any] | None:
        return self.records.get(candidate_hash(candidate))

    def record(self, candidate: AlphaCandidate, *, status: str = "generated", alpha_id: str = "") -> str:
        key = candidate_hash(candidate)
        self.records[key] = {
            "alpha_hash": key,
            "candidate_id": candidate.candidate_id,
            "paper_id": candidate.paper_id,
            "alpha_id": alpha_id,
            "status": status,
            "payload": candidate.payload(),
        }
        return key

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
