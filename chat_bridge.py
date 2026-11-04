"""Read one chat attachment payload from stdin and create an inbox job."""

from __future__ import annotations

import json
import sys

from pipeline.chat_bridge import receive_attachment


def main() -> int:
    payload = json.load(sys.stdin)
    manifest = receive_attachment(payload)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
