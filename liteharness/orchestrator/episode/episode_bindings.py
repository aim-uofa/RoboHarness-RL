"""Preflight binding consumption and environment-owned round comparability."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from liteharness.orchestrator.config.policy_finish import admitted_abort_round

class SupervisorError(RuntimeError):
    """The trusted causal episode loop cannot continue."""


def _qualified_runtime_binding(
    run_root: Path, runtime_config: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Load the exact external control binding accepted by preflight."""

    kind = runtime_config.get("kind")
    if kind not in {"libero_pro"}:
        return None
    path = run_root / "preflight.json"
    try:
        preflight = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SupervisorError(
            "LIBERO run lacks its passing controller preflight binding"
        ) from exc
    checks = preflight.get("checks") if isinstance(preflight, Mapping) else None
    matches = [
        item for item in checks if isinstance(item, Mapping)
        and item.get("check") == "libero_controller_action_contract"
    ] if isinstance(checks, list) else []
    detail = matches[0].get("detail") if len(matches) == 1 else None
    if (
        len(matches) != 1
        or matches[0].get("passed") is not True
        or not isinstance(detail, Mapping)
        or detail.get("schema")
        != "liteharness.libero-controller-qualification.v1"
    ):
        raise SupervisorError(
            "LIBERO controller preflight binding is absent or invalid"
        )
    return dict(detail)


ROUND_COMPARABILITY_FIELDS = (
    "round_end_basis", "protocol_comparable", "upstream_ending_condition",
)




def _round_comparability(verdict: Mapping[str, Any] | None) -> dict[str, Any]:
    """Mirror the environment's own round-ending classification, or nulls."""

    source = verdict if isinstance(verdict, Mapping) else {}
    return {field: source.get(field) for field in ROUND_COMPARABILITY_FIELDS}


