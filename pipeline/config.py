"""Configuration loading for the paper-to-Alpha pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import PipelineConfig


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load JSON configuration, falling back to safe dry-run defaults."""

    if path is None:
        return PipelineConfig()

    config_path = Path(path)
    values: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    defaults = PipelineConfig().to_dict()
    defaults.update(values)
    return PipelineConfig(**defaults)
