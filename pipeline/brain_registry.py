"""Verified BRAIN field/operator registry.

The registry is deliberately explicit. The mapper must not turn an unknown
paper concept into executable BRAIN code by guessing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RegistryEntry:
    name: str
    aliases: tuple[str, ...] = ()
    source: str = ""
    notes: str = ""
    regions: tuple[str, ...] = ()


@dataclass
class BrainRegistry:
    fields: dict[str, RegistryEntry] = field(default_factory=dict)
    operators: dict[str, RegistryEntry] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "BrainRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            fields={key: _entry(key, value) for key, value in payload.get("fields", {}).items()},
            operators={key: _entry(key, value) for key, value in payload.get("operators", {}).items()},
        )

    def resolve_field(self, requested: str) -> RegistryEntry | None:
        return _resolve(requested, self.fields)

    def resolve_operator(self, requested: str) -> RegistryEntry | None:
        return _resolve(requested, self.operators)


def _entry(name: str, value: dict) -> RegistryEntry:
    return RegistryEntry(
        name=name,
        aliases=tuple(value.get("aliases", [])),
        source=value.get("source", ""),
        notes=value.get("notes", ""),
        regions=tuple(value.get("regions", [])),
    )


def _normalize(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum() or character == "_")


def _resolve(requested: str, entries: dict[str, RegistryEntry]) -> RegistryEntry | None:
    normalized = _normalize(requested)
    for entry in entries.values():
        names = (entry.name, *entry.aliases)
        if normalized in {_normalize(name) for name in names}:
            return entry
    return None
