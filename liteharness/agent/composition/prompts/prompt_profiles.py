# SPDX-License-Identifier: Apache-2.0
"""Single source of student prefix text and concise tool descriptions.

The context pipeline renders these assets when applying its selected profile.
Assets live alongside the other policy resources and are loaded by relative path.
Loading semantics are preserved from the derived context-window implementation.
"""
from __future__ import annotations

import json
from pathlib import Path

PREFIX_PROFILES = ("student_v2", "student_libero_v1")
PROMPT_ROOT = Path(__file__).resolve().parents[3] / "policy" / "prompts"


def text(profile: str, name: str) -> str:
    """Load model-visible prefix text without altering internal whitespace."""
    return (PROMPT_ROOT / profile / f"{name}.md").read_text(encoding="utf-8").strip()


def tool_descriptions(profile: str) -> dict[str, str]:
    """Load optional per-tool prose; profiles may use the default tool prose."""
    if not profile:
        return {}
    path = PROMPT_ROOT / profile / "tools.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}
