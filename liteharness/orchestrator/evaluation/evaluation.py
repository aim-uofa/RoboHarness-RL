"""Lightweight completion checks for a finished episode.

Evaluation reads the run's plan, status and result without scanning artifacts.
Synthetic episodes and multi-round session aggregates may have a null verdict;
benchmark replay admission separately requires a boolean official verdict.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .evidence_io import EvaluationError, _load


def evaluate(
    run_root: Path, *, identity: str = "live", persist: bool = True,
) -> dict[str, Any]:
    """Return completion integrity, optionally writing ``evaluation.json``.

    ``identity`` remains accepted for read-only callers of the former evaluator.
    Neither mode changes the source records or their permissions.
    """
    if identity not in {"live", "backfill"}:
        raise EvaluationError("unknown evaluation identity mode")
    root = Path(run_root).resolve()
    reasons: list[str] = []
    records = {}
    for name in ("plan", "status", "result"):
        try:
            records[name] = _load(root / f"{name}.json")
        except (EvaluationError, ValueError):
            records[name] = {}
            reasons.append(f"{name}_missing_or_malformed")
    plan, status, result = (records[name] for name in ("plan", "status", "result"))
    if result.get("state") != "completed" or status.get("state") != "completed":
        reasons.append("episode_not_completed")
    run_id = result.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        reasons.append("run_id_missing")
    elif "run_id" in status and status["run_id"] != run_id:
        reasons.append("run_id_mismatch")
    verdict = result.get("official_success")
    runtime = plan.get("runtime")
    null_verdict = (
        isinstance(runtime, dict) and runtime.get("kind") == "synthetic"
    ) or isinstance(plan.get("session"), dict)
    if type(verdict) is not bool and not (null_verdict and verdict is None):
        reasons.append("official_verdict_missing")
    if "official_success" not in status or status["official_success"] is not verdict:
        reasons.append("official_verdict_mismatch")
    if result.get("auxiliary_failures"):
        reasons.append("auxiliary_failure_requires_review")
    trace = root / "agent-events.jsonl"
    try:
        if not trace.is_file() or trace.stat().st_size == 0:
            reasons.append("agent_events_missing_or_empty")
    except OSError:
        reasons.append("agent_events_missing_or_empty")
    evaluation = {
        "schema": "liteharness.evaluation.v1",
        "run_id": run_id,
        "status": "invalid" if reasons else "valid",
        "reasons": sorted(set(reasons)),
        "official_success": verdict,
        "state": result.get("state"),
        "termination": result.get("termination"),
    }
    if persist:
        temporary = root / "evaluation.json.tmp"
        try:
            temporary.write_text(
                json.dumps(evaluation, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, root / "evaluation.json")
        finally:
            temporary.unlink(missing_ok=True)
    return evaluation
