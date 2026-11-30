"""Source-owned hard action envelopes for registered environments."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from liteharness.contracts.workspace import normalize_workspace_bounds


LIBERO_PRO_PANDA_TABLETOP_V1 = "libero_pro_panda_tabletop_v1"
LIBERO_PRO_PANDA_HYBRID_MOTION_V1 = "libero_pro_panda_hybrid_motion_v1"

_PROFILES: dict[str, dict[str, Any]] = {
    LIBERO_PRO_PANDA_TABLETOP_V1: {
        "schema": "liteharness.action-workspace-profile.v1",
        "profile_id": LIBERO_PRO_PANDA_TABLETOP_V1,
        "environment_id": "libero_pro",
        "embodiment_id": "franka_panda",
        "frame": "LIBERO world",
        "semantics": "hard_action_envelope_not_reachability",
        "bounds_m": {
            "x": [-0.60, 0.60],
            "y": [-0.50, 0.50],
            "z": [-0.10, 1.30],
        },
        "provenance": {
            "kind": "pinned_backend_scene_extent_and_regression_fixture",
            "backend": "LIBERO-Pro",
            "controller": "OSC_POSE",
            "qualification": "required_before_live_resume",
        },
    },
    LIBERO_PRO_PANDA_HYBRID_MOTION_V1: {
        "schema": "liteharness.action-workspace-profile.v1",
        "profile_id": LIBERO_PRO_PANDA_HYBRID_MOTION_V1,
        "environment_id": "libero_pro",
        "embodiment_id": "franka_panda",
        "frame": "LIBERO world",
        "semantics": "hard_action_envelope_not_reachability",
        "bounds_m": {
            "x": [-0.60, 0.60],
            "y": [-0.50, 0.50],
            "z": [-0.10, 1.30],
        },
        "provenance": {
            "kind": "pinned_backend_scene_extent_and_regression_fixture",
            "backend": "LIBERO-Pro",
            "controller": "CUROBO_JOINT_POSITION+OSC_POSE",
            "qualification": "required_before_live_resume",
        },
    },

}


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def resolve_workspace_profile(profile_id: str) -> dict[str, Any]:
    try:
        body = dict(_PROFILES[profile_id])
    except KeyError as exc:
        raise ValueError(f"unknown action workspace profile: {profile_id}") from exc
    body["bounds_m"] = normalize_workspace_bounds(body["bounds_m"])
    return {**body, "profile_sha256": _digest(body)}


__all__ = [
    "LIBERO_PRO_PANDA_HYBRID_MOTION_V1", "LIBERO_PRO_PANDA_TABLETOP_V1",
    "resolve_workspace_profile",
]
