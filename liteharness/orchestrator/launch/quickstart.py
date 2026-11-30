"""A bounded Synthetic episode through the normal plan, preflight and launch path."""
from __future__ import annotations

import argparse
import os
import time
from typing import Any


def synthetic_spec() -> dict[str, Any]:
    protocol = os.environ.get("LITEHARNESS_PROVIDER", "openai_compatible")
    if protocol not in {"openai_compatible"}:
        raise ValueError("LITEHARNESS_PROVIDER must be openai_compatible")
    fallback_key = "OPENAI_API_KEY"
    key_env = "LITEHARNESS_API_KEY" if os.environ.get("LITEHARNESS_API_KEY") else fallback_key
    if not os.environ.get(key_env):
        raise ValueError(f"Set LITEHARNESS_API_KEY or {fallback_key} before running the quickstart")
    default_url = "https://api.openai.com/v1"
    endpoint = os.environ.setdefault("LITEHARNESS_BASE_URL", default_url).rstrip("/")
    model = os.environ.get("LITEHARNESS_MODEL", "gpt-4.1-mini")
    if not model:
        raise ValueError("Set LITEHARNESS_MODEL to the model ID served by your endpoint")
    from urllib.parse import urlsplit
    parsed = urlsplit(endpoint)
    transport = "loopback_http_v1" if parsed.scheme == "http" and parsed.hostname in {
        "localhost", "127.0.0.1", "::1",
    } else "https_v1"
    return {
        "schema": "liteharness.run-spec.v1", "experiment": "quickstart", "config": "synthetic-native",
        "milestone": "M0", "task": "move-once", "seed": 0, "evidence_tier": "diagnostic",
        "output_workspace": "outputs/quickstart",
        "task_instruction": "Read the robot manual, then use robot.submit_action to move the left end "
            "effector to position_m [0, 0, 1.02] with orientation_xyzw [0, 0, 0, 1]. "
            "This Synthetic demonstration ends after one accepted action.",
        "policy": {
            "kind": "native_api", "provider": protocol, "model": model, "endpoint": endpoint,
            "endpoint_transport": transport, "api_key_env": key_env, "base_url_env": "LITEHARNESS_BASE_URL",
            "context_window_tokens": 32768, "max_output_tokens": 2048,
            "supports_images": os.environ.get("LITEHARNESS_SUPPORTS_IMAGES", "1") != "0",
            "stream": False, "require_live_marker": False,
            "reasoning_effort": os.environ.get("LITEHARNESS_REASONING_EFFORT", "provider_default"),
        },
        "runtime": {"kind": "synthetic", "terminal_actions": 1,
                    "workspace_bounds_m": {"x": [-0.6, 0.6], "y": [-0.4, 0.4], "z": [0.7, 1.45]}},
        "budgets": {"max_robot_decisions": 1, "max_model_calls": 6,
                    "max_sim_steps": 1, "wall_time_s": 120},
        "policy_context": {
            "codex_project": ["liteharness/policy/synthetic/project-v1.md"],
            "episode_prefix": ["liteharness/policy/synthetic/thin-react-v1.md"],
            "tool_manual": ["liteharness/policy/synthetic/manual-v1.md"],
        },
        "qualification": {"required": False},
    }


def command_run(args: argparse.Namespace) -> int:
    from liteharness.orchestrator import cli

    if args.provider == "scripted":
        return _run_scripted(args)
    if any(value is not None for value in (args.output_dir, args.task, args.max_steps)):
        raise ValueError("--output-dir, --task and --max-steps require --provider scripted for Synthetic")
    plan = cli.resolve_run_spec(synthetic_spec())
    preflight = cli._preflight(plan)
    if not preflight["passed"]:
        return 2
    run_id = cli._spawn(plan, preflight, yes=True)
    root = cli._run_root(run_id)
    pid = cli._load(root / "process.json")["pid"]
    print(f"episode: {root}", flush=True)
    deadline = time.monotonic() + plan["budgets"]["wall_time_s"] + 15
    try:
        while time.monotonic() < deadline:
            try:
                finished = os.waitpid(pid, os.WNOHANG)[0] == pid
            except ChildProcessError:
                finished = not cli._pid_alive(pid)
            if (root / "result.json").is_file() and finished:
                result = cli._load(root / "result.json")
                print(f"state: {result['state']}; model calls: {result.get('model_calls', 0)}; "
                      "official_success: null (Synthetic has no benchmark verdict)")
                if (root / "evaluation.json").is_file() and cli._load(root / "evaluation.json").get("status") == "valid":
                    print("evidence: evaluated (valid)")
                else:
                    print(f"evaluation missing or invalid; inspect {root / 'supervisor.log'}")
                    return 1
                return 0 if result["state"] == "completed" else 1
            if finished and not (root / "result.json").is_file():
                raise RuntimeError(f"Supervisor stopped before writing a result; inspect {root / 'supervisor.log'}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        cli.command_stop(run_id)
        return 130
    cli.command_stop(run_id)
    raise RuntimeError(f"Quickstart exceeded its bounded deadline; inspect {root / 'supervisor.log'}")


def _run_scripted(args: argparse.Namespace) -> int:
    """Exercise the normal coordinator without credentials or a model server."""
    from pathlib import Path
    from liteharness.orchestrator.config.spec import resolve_run_spec
    from liteharness.orchestrator.launch.coordinator import run_episode
    from liteharness.orchestrator.episode.episode_records import _atomic_json

    max_steps = args.max_steps if args.max_steps is not None else 5
    if max_steps < 1:
        raise ValueError("--max-steps must be positive")
    spec = {
        "schema": "liteharness.run-spec.v1", "experiment": "quickstart",
        "config": "synthetic-scripted", "milestone": "M0", "task": args.task or "move-once",
        "seed": 0, "evidence_tier": "diagnostic", "output_workspace": "outputs/quickstart",
        "task_instruction": "Move the left end effector to position [0, 0, 1.02].",
        "policy": {"kind": "scripted", "model": "scripted", "provider": "scripted",
                   "tool_surface": {"profile": "robot_runtime_v1"},
                   "reasoning_effort": "none", "actions": [{
            "action": "move_pose", "arm": "left", "position_m": [0, 0, 1.02],
            "orientation_xyzw": [0, 0, 0, 1],
        }]},
        "runtime": {"kind": "synthetic", "terminal_actions": 1,
                    "workspace_bounds_m": {"x": [-0.6, 0.6], "y": [-0.4, 0.4], "z": [0.7, 1.45]}},
        "budgets": {"max_robot_decisions": max_steps, "max_model_calls": max_steps,
                    "max_sim_steps": max_steps, "wall_time_s": 120},
        "policy_context": {
            "codex_project": ["liteharness/policy/synthetic/project-v1.md"],
            "episode_prefix": ["liteharness/policy/synthetic/thin-react-v1.md"],
            "tool_manual": ["liteharness/policy/synthetic/manual-v1.md"],
        },
        "qualification": {"required": False},
    }
    plan = resolve_run_spec(spec)
    root = (args.output_dir or Path("outputs/quickstart") / plan["plan_id"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    _atomic_json(root / "plan.json", plan)
    result = run_episode(run_root=root, plan=plan, run_id=root.name)
    print(f"episode: {root}")
    print(f"state: {result['state']}; official_success: null (Synthetic has no benchmark verdict)")
    return 0 if result["state"] == "completed" else 1
