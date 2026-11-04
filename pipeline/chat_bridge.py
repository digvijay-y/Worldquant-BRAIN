"""Provider-neutral bridge for chat attachment payloads."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ -]+")


def receive_attachment(
    payload: dict[str, Any],
    *,
    inbox: str | Path = "research/inbox",
) -> Path:
    """Receive a base64 attachment payload and create a processing job.

    Expected payload:

    {
        "filename": "paper.pdf",
        "data_base64": "...",
        "provider": "openai",
        "model": "gpt-6.1-sol",
        "regions": ["USA"]
    }
    """

    filename = str(payload.get("filename", "paper.pdf"))
    filename = SAFE_FILENAME.sub("_", Path(filename).name).strip() or "paper.pdf"
    encoded = payload.get("data_base64")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Attachment payload must include non-empty data_base64.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("data_base64 is not valid base64.") from exc
    if not data:
        raise ValueError("Attachment is empty.")
    if len(data) > 50 * 1024 * 1024:
        raise ValueError("Attachment exceeds the 50 MB safety limit.")

    digest = hashlib.sha256(data).hexdigest()[:16]
    job_id = f"job_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{digest}"
    job_dir = Path(inbox) / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    attachment = job_dir / filename
    attachment.write_bytes(data)
    manifest = {
        "job_id": job_id,
        "attachment": str(attachment),
        "source_name": filename,
        "provider": payload.get("provider", "openai"),
        "model": payload.get("model", "gpt-6.1-sol"),
        "regions": payload.get("regions") or ["USA"],
        "categories": payload.get("categories") or [],
        "status": "received",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = job_dir / "job.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path
