"""Robot tool definitions, manual sections and shared receipt helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from liteharness.agent.composition import ResolvedToolSurface, resolve_tool_surface
from liteharness.agent.tools.lifecycle.tool_errors import ToolError


ROUND_START_ISOLATION_SCHEMA = "liteharness.round-start-isolation.v1"


#: Control-root files that hold exactly one round of policy-visible state.
#: ``RobotToolRuntime.reset_round`` archives every one of them and
#: ``round_start_isolation`` proves none of them survived; a surface that adds
#: such a file extends ``per_round_control_files`` rather than either list.
PER_ROUND_CONTROL_FILES = (
    "current-observation.json",
    "submitted-action.json",
    "policy-task-check.json",
    "policy-finish.json",
)


TOOL_DEFINITIONS = (
    {
        "name": "observation.dump_state",
        "description": (
            "Read the latest or one saved policy-visible state step. Returns public state, "
            "camera/modality inventory and the selected step's main-camera image."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"step": {"type": ["integer", "null"], "minimum": 0}},
            "additionalProperties": False,
        },
    },
    {
        "name": "vision.inspect",
        "description": "Inspect a current or saved policy-visible camera image or crop.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "camera": {"type": "string"},
                "modality": {"type": "string", "enum": ["rgb", "depth"]},
                "crop": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "resolution": {"type": "string", "enum": ["thumbnail", "full"]},
                "step": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["camera"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geometry.query",
        "description": "Back-project pixels, project world points, or summarize region depth.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "camera": {"type": "string"},
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "minItems": 1, "maxItems": 16},
                "region": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "world_points_m": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "minItems": 1, "maxItems": 16},
                "window_px": {"type": "integer", "minimum": 0, "maximum": 15},
                "step": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["camera"],
            "oneOf": [
                {"required": ["points"]},
                {"required": ["region"]},
                {"required": ["world_points_m"]},
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "robot.read_manual",
        "description": "Read one named section of the robot manual.",
        "inputSchema": {
            "type": "object",
            "properties": {"section": {"type": "string"}},
            "required": ["section"],
            "additionalProperties": False,
        },
    },
    {
        "name": "robot.submit_action",
        "description": "Submit one pose-only motion or one close-in-place gripper command.",
        "inputSchema": {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "const": "move_pose"},
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "position_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "orientation_xyzw": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    },
                    "required": ["action", "arm", "position_m", "orientation_xyzw"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "const": "set_gripper"},
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "gripper": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["action", "arm", "gripper"],
                    "additionalProperties": False,
                },
            ],
        },
    },
)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manual_sections(path: Path) -> tuple[str, ...]:
    """Return the exact ordered level-two headings from one bound manual."""

    text = path.read_text(encoding="utf-8")
    sections = tuple(
        line[3:].strip() for line in text.splitlines() if line.startswith("## ")
    )
    if not sections or any(not section for section in sections):
        raise ToolError("manual must contain non-empty level-two sections")
    if len(sections) != len(set(sections)):
        raise ToolError("manual level-two sections must be unique")
    return sections


def tool_definitions(
    allowed_tools: Sequence[str] | None = None, *, manual_path: Path | None = None,
    surface: ResolvedToolSurface | None = None,
    profile_id: str = "robot_runtime_v1",
    component_overrides: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the advertised tool surface for one concrete Runtime manual."""

    resolved = surface or resolve_tool_surface(
        profile_id, component_overrides=component_overrides,
    )
    base_definitions = resolved.definitions
    selected = (
        {item["name"] for item in base_definitions}
        if allowed_tools is None else set(allowed_tools)
    )
    definitions = [
        copy.deepcopy(item) for item in base_definitions if item["name"] in selected
    ]
    if manual_path is not None and any(
        definition["name"] == "robot.read_manual" for definition in definitions
    ):
        sections = list(manual_sections(manual_path))
        for definition in definitions:
            if definition["name"] == "robot.read_manual":
                definition["inputSchema"]["properties"]["section"]["enum"] = sections
                break
    return definitions


def _append(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _finite_vector(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ToolError(f"{label} must contain {length} numbers")
    output = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ToolError(f"{label} must contain finite numbers")
        output.append(float(item))
    return output
