"""Resolve eager environment/embodiment prompt sources from public metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .assets import load_policy_asset


PUBLIC_ENVIRONMENT_CONTEXT_SCHEMA = "liteharness.public-environment-context.v1"
ENVIRONMENT_PROMPT_PROFILE_SCHEMA = "liteharness.environment-prompt-profile.v1"


class EnvironmentContextError(RuntimeError):
    """Public environment metadata has no qualified prompt profile."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_environment_prompt_profile(
    metadata: Mapping[str, Any], *, project_root: Path,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Select one source-bound prompt profile without experiment-name logic."""

    value = dict(metadata)
    if value.get("schema") != PUBLIC_ENVIRONMENT_CONTEXT_SCHEMA:
        raise EnvironmentContextError("public environment context schema is invalid")
    required = {
        "environment_id", "embodiment_id", "robot_models", "controller",
        "public_cameras",
    }
    if not required.issubset(value):
        raise EnvironmentContextError("public environment context is incomplete")
    if not all(isinstance(value.get(field), str) and value[field] for field in (
        "environment_id", "embodiment_id", "controller",
    )):
        raise EnvironmentContextError("public environment context identity is invalid")
    if not isinstance(value["robot_models"], list) or not all(
        isinstance(item, str) and item for item in value["robot_models"]
    ):
        raise EnvironmentContextError("public robot_models are invalid")
    if not isinstance(value["public_cameras"], list) or not all(
        isinstance(item, str) and item for item in value["public_cameras"]
    ):
        raise EnvironmentContextError("public cameras are invalid")

    profiles = []
    root = project_root.resolve()
    profile_root = root / "liteharness/policy/synthetic"
    candidates = []
    # Robot student channels and their public geometry live in the baseline
    # itself. Synthetic retains its small environment/embodiment profile.
    from ..baseline import BASELINE_CATALOGS

    for relative in BASELINE_CATALOGS.values():
        path = root / relative
        catalog = json.loads(load_policy_asset(root, relative, label="student baseline").data)
        for instance in catalog["instances"].values():
            candidates.append((path, {
                "schema": ENVIRONMENT_PROMPT_PROFILE_SCHEMA,
                "profile_id": instance["environment_prompt_profile"],
                "match": instance["environment_match"],
                "policy_context": instance["policy_context"],
                "public_geometry_descriptor": instance["public_geometry_descriptor"],
            }))
    for path in sorted(profile_root.glob("context-profile-*.json")):
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EnvironmentContextError(f"invalid environment prompt profile: {path}") from exc
        candidates.append((path, profile))
    for path, profile in candidates:
        if not isinstance(profile, dict) or profile.get("schema") != (
            ENVIRONMENT_PROMPT_PROFILE_SCHEMA
        ):
            raise EnvironmentContextError(f"invalid environment prompt profile: {path}")
        match = profile.get("match")
        if not isinstance(match, Mapping):
            raise EnvironmentContextError(f"environment prompt profile lacks match: {path}")
        if (
            (profile_id is None or profile.get("profile_id") == profile_id)
            and
            match.get("environment_id") == value["environment_id"]
            and match.get("embodiment_id") == value["embodiment_id"]
            and match.get("robot_models") == value["robot_models"]
            and match.get("controller") == value["controller"]
            and match.get("public_cameras") == value["public_cameras"]
        ):
            profiles.append((path, profile))
    if profile_id is None and len(profiles) > 1:
        explicitly_default = [
            item for item in profiles if item[1].get("default") is True
        ]
        ordinary_profiles = [
            item for item in profiles if item[1].get("default") is not False
        ]
        profiles = explicitly_default or (
            ordinary_profiles if len(ordinary_profiles) == 1 else [
                item for item in profiles
                if item[0].name == "context-profile-v1.json"
            ]
        )
    if len(profiles) != 1:
        raise EnvironmentContextError(
            "public environment context must match exactly one prompt profile"
        )
    profile_path, profile = profiles[0]
    metadata_sha256 = hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    identity = {
        "schema": ENVIRONMENT_PROMPT_PROFILE_SCHEMA,
        "profile_id": profile["profile_id"],
        "profile_path": profile_path.relative_to(root).as_posix(),
        "profile_sha256": _sha256(profile_path),
        "metadata_sha256": metadata_sha256,
    }
    if "policy_context" in profile:
        from .embodiment_geometry import bind_public_geometry_descriptor, load_public_geometry_binding

        context = profile["policy_context"]
        for channel in ("harness_system", "project_instructions", "episode_task"):
            for source in context[channel]:
                load_policy_asset(root, source, label=f"student {channel}", error=EnvironmentContextError)
        descriptor = bind_public_geometry_descriptor(profile["public_geometry_descriptor"], project_root=root)
        load_public_geometry_binding(descriptor, project_root=root)
        return {**identity, "policy_context": context, "public_geometry_descriptor": descriptor}
    sources = profile.get("sources")
    if not isinstance(sources, Mapping) or set(sources) != {
        "environment_policy", "embodiment_policy",
    }:
        raise EnvironmentContextError("environment prompt profile sources are invalid")
    resolved_sources: dict[str, str] = {}
    for kind, raw in sources.items():
        if not isinstance(raw, str) or not raw:
            raise EnvironmentContextError(f"environment prompt source {kind} is invalid")
        source = (root / raw).resolve()
        if not source.is_file() or not source.is_relative_to(root):
            raise EnvironmentContextError(f"environment prompt source is unavailable: {raw}")
        resolved_sources[kind] = Path(raw).as_posix()
    return {**identity, **resolved_sources}
