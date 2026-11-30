"""RunPlan source metadata and live model-visible content identity."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from liteharness.orchestrator.evaluation.model_visible import model_visible_sha256

POLICY_IDENTITY_SCHEMA = "liteharness.run-plan-policy-identity.v2"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_KEYS = frozenset({"schema", "model_visible_sha256"})


def bind_policy_identity(portable: Mapping[str, Any], *, root: Path) -> dict[str, Any]:
    """The ``policy_identity`` block of a plan whose other blocks are resolved."""

    identity: dict[str, Any] = {"schema": POLICY_IDENTITY_SCHEMA}
    identity["model_visible_sha256"] = model_visible_sha256(portable, root=root)
    return identity


def valid_plan_identity(plan: Mapping[str, Any]) -> bool:
    """True when ``source`` is ``{commit, dirty}`` and any ``policy_identity`` is well formed."""

    source = plan.get("source")
    if (
        not isinstance(source, Mapping)
        or set(source) != {"commit", "dirty"}
        or not isinstance(source.get("commit"), str)
        or not source["commit"]
        or not isinstance(source.get("dirty"), bool)
    ):
        return False
    if "policy_identity" not in plan:
        return True
    identity = plan["policy_identity"]
    if not isinstance(identity, Mapping) or identity.get("schema") != POLICY_IDENTITY_SCHEMA:
        return False
    return set(identity) == _KEYS and _hex(identity.get("model_visible_sha256"))


def _hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None
