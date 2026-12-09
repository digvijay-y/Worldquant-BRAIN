"""Stable data contracts for the paper-to-Alpha pipeline.

The first implementation deliberately uses standard-library dataclasses so the
dry-run path works before the full simulation stack is installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Provenance:
    source: str
    locator: str = ""
    excerpt: str = ""


@dataclass
class Hypothesis:
    hypothesis_id: str
    statement: str
    mechanism: str = ""
    category: str = "unclassified"
    holding_horizon: str = ""
    required_inputs: list[str] = field(default_factory=list)
    candidate_formulas: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    provenance: list[Provenance] = field(default_factory=list)


@dataclass
class PaperRecord:
    paper_id: str
    title: str
    source_path: str
    extracted_at: str = field(default_factory=utc_now)
    abstract: str = ""
    hypotheses: list[Hypothesis] = field(default_factory=list)
    provenance: list[Provenance] = field(default_factory=list)
    extraction_status: str = "heuristic_draft"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


@dataclass
class PipelineConfig:
    regions: list[str] = field(default_factory=lambda: ["USA"])
    categories: list[str] = field(
        default_factory=lambda: [
            "momentum",
            "reversal",
            "value",
            "quality",
            "volatility",
            "event",
            "alternative_data",
            "fundamental",
        ]
    )
    universes: list[str] = field(default_factory=lambda: ["TOP3000"])
    delays: list[int] = field(default_factory=lambda: [1])
    screening_batch_limit: int = 50
    confirmation_batch_limit: int = 20
    dry_run: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MappingItem:
    requested: str
    resolved: str = ""
    status: str = "unmappable"
    rationale: str = ""
    source: str = ""


@dataclass
class BrainMapping:
    paper_id: str
    hypothesis_id: str
    fields: list[MappingItem] = field(default_factory=list)
    operators: list[MappingItem] = field(default_factory=list)
    status: str = "needs_review"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlphaCandidate:
    candidate_id: str
    paper_id: str
    hypothesis_id: str
    expression: str
    language: str = "FASTEXPR"
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 15
    neutralization: str = "SUBINDUSTRY"
    truncation: float = 0.08
    pasteurization: str = "ON"
    test_period: str = "P1Y6M"
    unit_handling: str = "VERIFY"
    nan_handling: str = "OFF"
    max_trade: str = "ON"
    visualization: bool = False
    lookback: int | None = None
    category: str = "unclassified"
    parent_candidate_id: str = ""
    provenance: list[Provenance] = field(default_factory=list)

    def payload(self) -> dict[str, Any]:
        settings = {
            "instrumentType": "EQUITY",
            "region": self.region,
            "universe": self.universe,
            "delay": self.delay,
            "decay": self.decay,
            "neutralization": self.neutralization,
            "truncation": self.truncation,
            "pasteurization": self.pasteurization,
            "testPeriod": self.test_period,
            "unitHandling": self.unit_handling,
            "nanHandling": self.nan_handling,
            "maxTrade": self.max_trade,
            "language": self.language,
            "visualization": self.visualization,
        }
        if self.language == "PYTHON":
            # BRAIN's Python Alpha endpoint rejects Fast Expression-only
            # unitHandling and nanHandling settings.
            settings.pop("unitHandling")
            settings.pop("nanHandling")
            settings["lookback"] = self.lookback or 260
            settings["maxPosition"] = "OFF"
        return {
            "type": "REGULAR",
            "settings": settings,
            "regular": self.expression,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"payload": self.payload()}
