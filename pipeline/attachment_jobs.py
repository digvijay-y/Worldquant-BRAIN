"""Attachment-to-job handoff for interactive chat workflows."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def create_attachment_job(
    attachment_path: str | Path,
    *,
    inbox: str | Path = "research/inbox",
    provider: str = "openai",
    model: str = "gpt-6.1-sol",
    regions: list[str] | None = None,
    categories: list[str] | None = None,
    universes: list[str] | None = None,
    delays: list[int] | None = None,
    target_theme: str = "",
    slm_proposal: bool = False,
) -> Path:
    """Copy an attachment into a reproducible job directory and write a manifest."""

    source = Path(attachment_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    job_id = f"job_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{digest}"
    job_dir = Path(inbox) / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    copied = job_dir / source.name
    shutil.copy2(source, copied)
    manifest = {
        "job_id": job_id,
        "attachment": str(copied),
        "source_name": source.name,
        "provider": provider,
        "model": model,
        "regions": regions or ["USA"],
        "universes": universes or ["TOP3000"],
        "delays": delays or [1],
        "target_theme": target_theme,
        "slm_proposal": slm_proposal,
        "categories": categories or [],
        "status": "received",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = job_dir / "job.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path
