"""Explicit safeguards for live BRAIN execution."""

from __future__ import annotations

import os


class LiveExecutionDenied(RuntimeError):
    pass


def require_live_confirmation(*, live_flag: bool, confirm_flag: bool) -> None:
    if not live_flag:
        raise LiveExecutionDenied("Live execution was not requested. Omit --live for dry-run planning.")
    if not confirm_flag:
        raise LiveExecutionDenied("Live execution requires --confirm.")
    if os.environ.get("BRAIN_ENABLE_LIVE", "").lower() not in {"1", "true", "yes"}:
        raise LiveExecutionDenied("Set BRAIN_ENABLE_LIVE=1 before enabling live BRAIN execution.")
