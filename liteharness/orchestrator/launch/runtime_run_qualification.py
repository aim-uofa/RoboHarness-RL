"""The one-time qualification ``liteharness run`` needs before a GPU task, reused when still valid.

- RoboTwin: a seed manifest that admits a seed of the task under the scene
  configuration (``benchmark_spec.admitted_seed_manifest``, launch
  preflight's rule); otherwise a scan of that task alone
  (``robotwin_evaluation prepare`` + ``qualify``) that stops at the first
  accepted seed.
"""

from __future__ import annotations

import os
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from liteharness.orchestrator.config.paths import PROJECT_ROOT, WORKSPACE_ROOT, link_logical_workspace
from liteharness.orchestrator.launch.runtime_run_services import run_with_progress

ROBOTWIN_SLOT = os.environ.get("LITEHARNESS_ROBOTWIN_SLOT", "robotwin-gpu0")   # local: see config/single-gpu.yaml robotwin-gpu1

Confirm = Callable[[str], None]


def _log(name: str) -> Path:
    return link_logical_workspace("liteharness-interactive") / "logs" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{name}.log"


def _newest(paths) -> list[Path]:
    return sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)


# --- RoboTwin -------------------------------------------------------------------------------------

def admitted_seed(path: Path, *, task: str, task_config: str, seed: int | None) -> int | None:
    """``seed``, or the first accepted seed, when the manifest at ``path`` admits it; else None."""
    from liteharness.orchestrator.config.benchmark_spec import admitted_seed_manifest

    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    for candidate in [seed] if seed is not None else list(manifest.get("accepted_seeds") or []):
        try:
            admitted_seed_manifest(path, task=task, seed=candidate, task_config=task_config)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        return candidate
    return None


def find_seed_manifest(task: str, *, task_config: str, seed: int | None,
                       workspace: Path | None = None) -> tuple[Path, int] | None:
    """The newest manifest admitting ``seed`` (or its first accepted seed) for ``task``."""
    from liteharness.orchestrator.evaluation.robotwin_evaluation import WORKSPACE

    for path in _newest((workspace or WORKSPACE).glob(f"qualification/*/seed-manifests/{task}.json")):
        admitted = admitted_seed(path, task=task, task_config=task_config, seed=seed)
        if admitted is not None:
            return path, admitted
    return None


def _scan_manifest(workspace: Path, checksum: str, task: str) -> Path:
    for prepared in _newest(workspace.glob("qualification/*/prepared-plan.json")):
        try:
            if json.loads(prepared.read_text()).get("plan_sha256") == checksum:
                return prepared.parent / "seed-manifests" / f"{task}.json"
        except (OSError, ValueError):
            continue
    raise RuntimeError("the seed scan finished without its qualification record")


def robotwin_seed(task: str, *, task_config: str, seed: int | None, candidates: int, requalify: bool,
                  confirm: Confirm, environ: Mapping[str, str], stream=None) -> tuple[Path, int]:
    """A seed manifest and admitted seed for ``task``, scanning once when none is reusable."""
    from liteharness.orchestrator.evaluation.robotwin_evaluation import WORKSPACE, prepare, save

    output = stream or sys.stderr
    if not requalify:
        found = find_seed_manifest(task, task_config=task_config, seed=seed)
        if found is not None:
            print(f"RoboTwin {task}: reusing seed {found[1]} from {found[0]}", file=output, flush=True)
            return found
    plan = prepare(robotwin_root=Path(environ["ROBOTWIN_ROOT"]), python=Path(environ["ROBOTWIN_PYTHON"]),
                   tasks=[task], slots=[ROBOTWIN_SLOT], candidate_count=candidates, accepted_per_task=1,
                   task_config=task_config)
    path = WORKSPACE / "preparations" / f"{time.time_ns()}" / "plan.json"
    save(path, plan)
    minutes = plan["qualification"]["estimated_wall_minutes"]
    confirm(f"RoboTwin {task}: one-time expert seed scan on this machine (up to {candidates} seeds from the "
            f"official start seed, stops at the first the expert solves). Upper-bound estimate {minutes:.1f} min; "
            "click_bell took 2.5 min on an RTX PRO 6000.")
    checksum = plan["plan_sha256"]
    run_with_progress([sys.executable, "-m", "liteharness.orchestrator.evaluation.robotwin_evaluation", "qualify",
                       "--plan", path, "--confirm", f"QUALIFY-ROBOTWIN:{checksum}"],
                      label=f"RoboTwin {task} seed scan", estimate=f"estimate <= {minutes:.0f} min",
                      log=_log(f"robotwin-{task}-seed-scan"), stream=output,
                      # 2: the scan finished but did not pass (no accepted seed); explained below.
                      accepted_codes=(0, 2))
    manifest = _scan_manifest(WORKSPACE, checksum, task)
    admitted = admitted_seed(manifest, task=task, task_config=task_config, seed=seed)
    if admitted is None:
        accepted = json.loads(manifest.read_text()).get("accepted_seeds") if manifest.is_file() else []
        if seed is not None:
            raise RuntimeError(f"seed {seed} is not admitted (accepted: {accepted}); omit --seed")
        raise RuntimeError(f"the scan accepted no seed of {task} among {candidates} candidates; "
                           "rerun with a larger --candidates")
    return manifest, admitted


# --- RoboDojo -------------------------------------------------------------------------------------

__all__ = ["admitted_seed", "find_seed_manifest", "robotwin_seed"]
