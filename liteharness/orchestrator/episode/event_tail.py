# SPDX-License-Identifier: Apache-2.0
"""Incremental event input for the headless control channel."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from liteharness import __version__
from .event_transcript import TERMINAL_STATES, read_json

class EventTail:
    """Incremental reader of complete JSON lines appended to one file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self._partial = b""

    def read(self) -> list[dict[str, Any]]:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except FileNotFoundError:
            return []
        self.offset += len(data)
        data = self._partial + data
        *complete, self._partial = data.split(b"\n")
        events = []
        for raw in complete:
            if raw.strip():
                try:
                    events.append(json.loads(raw))
                except ValueError:
                    continue          # a torn line is never fatal to a read-only watcher
        return events

def run_is_finished(run_root: Path) -> bool:
    return read_json(run_root / "status.json").get("state") in TERMINAL_STATES

def _version() -> str:
    return "v" + __version__
