"""Where approved test cases go. Publishing happens only after a person approves."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol


class Publisher(Protocol):
    def publish(self, key: str, payload: dict[str, Any]) -> str:
        """Store `payload` once under `key` and return where it went. Calling again with the
        same key must not create a second copy."""


def idempotency_key(story_id: str, cases: list[dict[str, Any]]) -> str:
    """The same story and the same approved cases always give the same key."""
    body = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", story_id)[:60]
    return f"{safe}-{hashlib.sha256(body.encode()).hexdigest()[:12]}"


class FilePublisher:
    """Writes `<dir>/<key>.json`. Stands in for a tracker (Jira, Xray, TestRail) behind the same
    interface; a real one would pass `key` as its idempotency or external id."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def publish(self, key: str, payload: dict[str, Any]) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", key):
            raise ValueError("unsafe publish key")
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{key}.json"
        if target.exists():
            return str(target)
        tmp = target.with_suffix(".part")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, target)  # a reader never sees half a file
        return str(target)
