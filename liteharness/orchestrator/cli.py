"""Operator CLI for plan, preflight, launch, stop and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from liteharness.orchestrator.evaluation.evaluation import EvaluationError, evaluate
from liteharness.orchestrator import runtime_cli
from liteharness.orchestrator.config import paths
from liteharness.orchestrator.launch.preflight import run_preflight
from liteharness.orchestrator.launch.provider_gateway import gateway_preflight
from liteharness.orchestrator.launch import run_scratch
from liteharness.orchestrator.config.spec import (
    PROJECT_ROOT, RunSpecError, load_run_spec, resolve_run_spec,
    require_launch_admission_for_spawn, validate_run_plan,
)
from liteharness.orchestrator.launch.resources import resolve_execution_resource
from liteharness.orchestrator.launch.coordinator import run_episode
from liteharness.agent.providers import load_builtin_provider_profiles
from liteharness.agent.providers.credentials import launch_environment
from liteharness.agent.evidence.policy_state import (
    PolicyStateError,
    load_policy_state,
    verify_policy_state,
)
from liteharness.agent.evidence.trajectory import (
    TrajectoryError, verify_agent_trace,
)


# Stable operator surface. Internal child-process commands are intentionally
# excluded; tests and the CLI reference bind this exact ordered set.
PUBLIC_COMMANDS = (
    "run",
    "doctor",
    "interactive",
    "validate",
    "plan",
    "preflight",
    "launch",
    "retry",
    "status",
    "workspace",
    "providers",
    "baselines",
    "stop",
    "state",
    "evaluate",
    "trace-validate",
)
INTERNAL_COMMANDS = ("_supervise",)


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def _operator_status(root: Path) -> dict[str, Any]:
    """The run's persisted status."""

    return _load(root / "status.json")


def _run_root(run_id: str) -> Path:
    return paths.resolve_run_root(run_id)


def _runtime_revision(runtime: Mapping[str, Any]) -> str | None:
    if runtime["kind"] == "libero_pro":
        return "/".join((
            runtime.get("environment_driver", "direct_libero_v1"),
            runtime["required_libero_pro_revision"][:12],
            runtime["required_data_revision"][:12],
        ))
    return runtime.get("required_revision")


def _display_plan(plan: Mapping[str, Any]) -> None:
    policy = plan["policy"]
    runtime = plan["runtime"]
    runtime_revision = _runtime_revision(runtime)
    rows = [
        ("plan", plan["plan_id"]), ("experiment/config", f"{plan['experiment']} / {plan['config']}"),
        ("milestone/task/seed", f"{plan['milestone']} / {plan['task']} / {plan['seed']}"),
        ("evidence", plan["evidence_tier"]),
        ("model", f"{policy['model']} / {policy['reasoning_effort']} / {policy['provider']}"),
        ("policy/runtime", f"{policy['kind']} / {runtime['kind']}"),
        ("baseline", str(policy.get("baseline", {}).get("id", "custom/legacy"))),
        ("tool surface", str(policy.get("tool_surface", {}).get("profile", "n/a"))),
        ("context retention", str(policy.get("context_retention", "n/a"))),
        ("tools", ", ".join(policy.get("tool_allowlist", ["robot.submit_action"]))),
        (
            "auto image",
            str(
                policy.get("supports_images", False)
                and policy.get("initial_observation") == "automatic"
            ),
        ),
        ("context projection", str(policy.get("context_projection", policy.get("context_profile", "n/a")))),
        ("agent session", str(policy.get("agent_session_backend", "n/a"))),
        ("rollover policy", str(policy.get("context_rollover_policy", "n/a"))),
        ("source", f"{plan['source']['commit']} dirty={plan['source']['dirty']}"),
        ("model visible", str(plan.get("policy_identity", {}).get("model_visible_sha256", "not recorded"))),
        ("evidence workspace", str(paths.workspace_from_plan(plan))),
        (
            "policy composition",
            plan.get("policy_composition", {}).get(
                "composition_sha256", plan["policy_context"]["composition_sha256"]
            ),
        ),
        ("runtime revision", runtime_revision or "synthetic"),
        (
            "execution resource",
            str(
                runtime.get("resource_binding", {}).get(
                    "profile_id", "implicit-exclusive-host"
                )
            ),
        ),
        ("budgets", json.dumps(plan["budgets"], sort_keys=True)),
        ("plan sha256", plan["plan_sha256"]),
        ("confirmation code", plan["confirmation_code"]),
    ]
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"{label:<{width}}  {value}")


def _preflight(plan: Mapping[str, Any], *, persist: bool = True, report: Any = print,
               compact: bool = False) -> dict[str, Any]:
    """``compact`` reports a failed check's detail only; the persisted record keeps every detail."""
    result = gateway_preflight(plan, run_preflight)  # loopback gateway client first
    if persist:
        _atomic(paths.workspace_from_plan(plan) / "preflight" / f"{plan['plan_sha256']}.json", result)
    for check in result["checks"]:
        line = f"[{'PASS' if check['passed'] else 'FAIL'}] {check['check']}"
        report(line if compact and check["passed"] else f"{line}: {check['detail']}")
    report(f"preflight: {'PASS' if result['passed'] else 'BLOCKED'}")
    return result


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _plan_resource_binding(plan: Mapping[str, Any]) -> dict[str, Any]:
    runtime = plan.get("runtime")
    if not isinstance(runtime, Mapping):
        raise RuntimeError("RunPlan runtime is unavailable for resource binding")
    binding = runtime.get("resource_binding")
    if isinstance(binding, Mapping):
        return dict(binding)
    return resolve_execution_resource(
        None,
        runtime_kind=str(runtime.get("kind", "synthetic")),
        required_host=(
            str(runtime["required_host"])
            if isinstance(runtime.get("required_host"), str)
            else None
        ),
    )


def _require_launchable(plan: Mapping[str, Any], *, retry: bool) -> None:
    require_launch_admission_for_spawn(plan)
    admission = plan.get("launch_admission")
    if not isinstance(admission, Mapping):
        return
    mode = admission.get("mode")
    if mode == "disabled":
        raise RuntimeError("this RunPlan is context-only and cannot be launched")
    if mode == "single_attempt_cell" and retry:
        raise RuntimeError("this RunPlan forbids retries after its cohort claim")


def _claim_launch_admission(
    plan: Mapping[str, Any], run_id: str | None = None,
) -> dict[str, Any] | None:
    """Atomically consume an optional plan-bound single-attempt cell."""

    admission = plan.get("launch_admission")
    if not isinstance(admission, Mapping):
        return None
    if admission.get("mode") != "single_attempt_cell":
        return None
    root = (
        paths.workspace_from_plan(plan) / "launch-admissions"
        / str(admission["cohort_id"])
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{admission['cell_id']}.json"
    claim = {
        "schema": "liteharness.run-launch-claim.v1",
        "run_id": run_id,
        "experiment": plan["experiment"],
        "config": plan["config"],
        "cohort_id": admission["cohort_id"],
        "cell_id": admission["cell_id"],
        "plan_id": plan["plan_id"],
        "plan_sha256": plan["plan_sha256"],
        "source_commit": plan["source"]["commit"],
        "created_unix_s": time.time(),
    }
    encoded = (
        json.dumps(claim, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{admission['cell_id']}.", suffix=".tmp", dir=root,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            # The immutable prior claim identifies the consumed attempt. A
            # corrupt record still blocks admission, but must not hide why.
            try:
                previous = _load(path)
                if not isinstance(previous, Mapping):
                    raise ValueError("claim is not an object")
                owner = (
                    f"run_id={previous.get('run_id') or 'unrecorded'}, "
                    f"plan_id={previous.get('plan_id', 'unknown')}, "
                    f"created_unix_s={previous.get('created_unix_s', 'unknown')}"
                )
            except (OSError, ValueError):
                owner = "existing claim metadata unavailable"
            raise RuntimeError(
                "single-attempt cohort cell was already claimed: "
                f"{admission['cohort_id']}/{admission['cell_id']}; {owner}; "
                "inspect that attempt; a new attempt requires separate authorization"
            ) from exc
        directory_descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "schema": claim["schema"],
        "path": str(path),
        "claim_sha256": hashlib.sha256(encoded).hexdigest(),
        "plan_sha256": plan["plan_sha256"],
    }


def _snapshot_launch_gate(plan: Mapping[str, Any], root: Path) -> None:
    """Copy the byte-verified admission gate into the run directory.

    The gate file under ``outputs/<experiment>/gates/`` is overwritten in
    place by every re-qualification, so the run directory keeps the exact
    launch-time bytes as its own qualification lineage.
    """

    admission = plan.get("launch_admission")
    if not isinstance(admission, Mapping) or admission.get("mode") == "disabled":
        return
    gate = admission.get("gate")
    if not isinstance(gate, Mapping) or not gate.get("path"):
        return
    workspace = paths.resolve_workspace_root(PROJECT_ROOT)
    payload = (workspace / str(gate["path"])).read_bytes()
    if (
        len(payload) != gate.get("bytes")
        or hashlib.sha256(payload).hexdigest() != gate.get("sha256")
    ):
        raise RuntimeError("launch gate changed while staging its run snapshot")
    target = root / "qualification"
    target.mkdir(parents=True, exist_ok=True)
    (target / "launch-gate.json").write_bytes(payload)
    _atomic(target / "launch-gate-snapshot.json", {
        "schema": "liteharness.launch-gate-snapshot.v1",
        "gate": {
            "path": gate["path"], "sha256": gate["sha256"],
            "bytes": gate["bytes"],
        },
    })


def _spawn(plan: Mapping[str, Any], preflight: Mapping[str, Any], *, yes: bool, retry_of: str | None = None, report: Any = print) -> str:
    validate_run_plan(plan)
    _require_launchable(plan, retry=retry_of is not None)
    if (
        preflight.get("schema") != "liteharness.preflight.v1"
        or preflight.get("passed") is not True
        or preflight.get("plan_id") != plan["plan_id"]
        or preflight.get("plan_sha256") != plan["plan_sha256"]
    ):
        raise RuntimeError("launch preflight is not bound to this passing RunPlan")
    from liteharness.runtime import source_identity
    if source_identity(PROJECT_ROOT) != plan['source']['commit']:
        raise RuntimeError('source changed after preflight; refusing to stage run')
    credentialed = launch_environment(plan, preflight, os.environ)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"--retry-{int(time.time() * 1000) % 1_000_000:06d}" if retry_of else ""
    run_id = f"{plan['plan_id']}--{stamp}{suffix}"
    root = paths.new_run_root(plan, run_id)
    if paths.existing_run_location(plan, run_id) is not None:
        raise RuntimeError(f"run-id already exists: {run_id}")
    scratch = run_scratch.stage_launch(plan, run_id)
    child_environment = {**credentialed, **run_scratch.environment(scratch)}
    try:
        launch_admission = _claim_launch_admission(plan, run_id)
        root.mkdir(parents=True)
        _atomic(root / "plan.json", plan)
        _atomic(root / "preflight.json", preflight)
        _atomic(root / "launch.json", {
            "run_id": run_id, "non_interactive_confirmation": bool(yes),
            "launcher_pid": os.getpid(), "created_unix_s": time.time(),
            "retry_of": retry_of,
            "workspace": paths.workspace_topology(),
            "execution_resource": _plan_resource_binding(plan),
            "launch_admission": launch_admission,
            "runtime_scratch": scratch,
        })
        _snapshot_launch_gate(plan, root)
        paths.register_run(run_id, plan, root)
        log = (root / "supervisor.log").open("a", encoding="utf-8")
        try:
            process = subprocess.Popen(
                [
                    sys.executable, "-m", "liteharness.orchestrator.cli",
                    "_supervise", run_id,
                ],
                cwd=PROJECT_ROOT, env=child_environment, stdout=log,
                stderr=subprocess.STDOUT, text=True, start_new_session=True,
            )
        finally:
            log.close()
    except Exception:
        run_scratch.discard(scratch)
        raise
    _atomic(root / "process.json", {
        "run_id": run_id, "pid": process.pid, "process_group": process.pid,
        "hostname": socket.gethostname(),
    })
    run_scratch.bind_owner(scratch, process.pid)
    report(f"launched {run_id} pid={process.pid}")
    report(f"status: python -m liteharness status {run_id}")
    return run_id


def command_launch(args: argparse.Namespace) -> int:
    spec = load_run_spec(args.run_spec)
    plan = resolve_run_spec(spec)
    _display_plan(plan)
    print(f"command              python -m liteharness launch {args.run_spec}")
    preflight = _preflight(plan)
    if not preflight["passed"]:
        return 2
    if not args.yes:
        answer = input(f"Type confirmation code {plan['confirmation_code']} to launch: ").strip()
        if answer != plan["confirmation_code"]:
            print("launch cancelled")
            return 3
    _spawn(plan, preflight, yes=bool(args.yes))
    return 0


def command_retry(args: argparse.Namespace) -> int:
    previous = _run_root(args.run_id)
    result = _load(previous / "result.json")
    # A refused proposal reached the environment although it spent no decision.
    dispatched = int(result.get("decisions", -1)) + int(result.get("refused_proposals", 0))
    if result.get("state") != "incomplete" or dispatched != 0:
        raise RuntimeError("retry is allowed only before any robot action was published")
    plan = _load(previous / "plan.json")
    validate_run_plan(plan)
    _require_launchable(plan, retry=True)
    _display_plan(plan)
    print(f"retry of             {args.run_id}")
    preflight = _preflight(plan)
    if not preflight["passed"]:
        return 2
    if not args.yes:
        answer = input(f"Type confirmation code {plan['confirmation_code']} to retry: ").strip()
        if answer != plan["confirmation_code"]:
            print("retry cancelled")
            return 3
    _spawn(plan, preflight, yes=bool(args.yes), retry_of=args.run_id)
    return 0


def command_supervise(run_id: str) -> int:
    root = _run_root(run_id)
    plan = _load(root / "plan.json")
    formal_plan = (
        plan.get("schema") == "liteharness.run-plan.v1"
        and isinstance(plan.get("plan_sha256"), str)
        and len(plan["plan_sha256"]) == 64
    )
    if formal_plan:
        validate_run_plan(plan)
        preflight = _load(root / "preflight.json")
        if (
            preflight.get("passed") is not True
            or preflight.get("plan_sha256") != plan["plan_sha256"]
            or preflight.get("plan_id") != plan["plan_id"]
        ):
            raise RuntimeError("supervisor preflight is not bound to its RunPlan")
        from liteharness.runtime import source_identity
        if source_identity(PROJECT_ROOT) != plan['source']['commit']:
            raise RuntimeError('supervisor source differs from the admitted RunPlan')
    try:
        result = run_episode(run_root=root, plan=plan, run_id=run_id)
        evaluate(root)
        return 0 if result["state"] == "completed" else 1
    finally:
        run_scratch.release(root)


def command_status(run_id: str | None) -> int:
    if run_id:
        root = _run_root(run_id)
        print(json.dumps(
            _operator_status(root), ensure_ascii=False, indent=2, sort_keys=True,
        ))
        return 0
    for root in paths.iter_run_roots():
        status = _load(root / "status.json") if (root / "status.json").is_file() else {"state": "staged"}
        plan = _load(root / "plan.json") if (root / "plan.json").is_file() else {}
        print(f"{root.name}\t{plan.get('experiment', '—')}\t{status.get('state')}\t{status.get('official_success', '—')}")
    return 0


def command_stop(run_id: str, *, report: Any = print) -> int:
    root = _run_root(run_id)
    process = _load(root / "process.json")
    if process.get("run_id") != run_id:
        raise RuntimeError("process record does not identify this run")
    if process.get("hostname") not in {None, socket.gethostname()}:
        raise RuntimeError(f"{run_id} is supervised on {process['hostname']}; run stop on that node")
    pid = int(process["pid"])
    probe = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False)
    if probe.returncode or run_id not in probe.stdout:
        raise RuntimeError("refusing to signal a PID that is not this supervisor")
    os.killpg(int(process["process_group"]), signal.SIGTERM)
    report(f"graceful stop requested for {run_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="liteharness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    quickstart = sub.add_parser("run", help="run a bounded Synthetic episode, or one GPU task with "
                                "--env libero|robotwin --task TASK (liteharness run --env robotwin --help)")
    quickstart.add_argument("--env", choices=("synthetic", *runtime_cli.GPU_ENVIRONMENTS), default="synthetic")
    quickstart.add_argument("--task", help="task label for the scripted Synthetic episode")
    quickstart.add_argument("--provider", choices=("native_api", "scripted"), default="native_api")
    quickstart.add_argument("--max-steps", type=int, help="scripted episode step budget (default: 5)")
    quickstart.add_argument("--output-dir", type=Path,
                            help="episode directory for the scripted Synthetic quickstart")
    doctor = sub.add_parser("doctor", help="check setup without displaying credentials or starting simulators")
    doctor.add_argument("--env", choices=("synthetic", "robotwin", "libero_pro"), default="synthetic")
    doctor.add_argument("--json", action="store_true")
    runtime_cli.add_forwarded_commands(sub)  # JSONL control channel for prepared runs
    read_only = {
        "validate": "validate and bind one RunSpec without writing a run",
        "plan": "print the resolved, content-addressed RunPlan",
        "preflight": "run launch gates without starting an episode",
    }
    for name, help_text in read_only.items():
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run_spec", type=Path)
    launch = sub.add_parser("launch", help="preflight and launch one confirmed run")
    launch.add_argument("run_spec", type=Path)
    launch.add_argument("--yes", action="store_true")
    retry = sub.add_parser("retry", help="retry an action-free incomplete run")
    retry.add_argument("run_id")
    retry.add_argument("--yes", action="store_true")
    status = sub.add_parser("status", help="show one run or the complete local run registry")
    status.add_argument("run_id", nargs="?")
    sub.add_parser(
        "workspace",
        help="show the shared evidence/state roots and legacy discovery roots",
    )
    providers = sub.add_parser(
        "providers", help="list reusable source-tracked provider registrations",
    )
    providers.add_argument("--json", action="store_true")
    baselines = sub.add_parser(
        "baselines", help="inspect the host-independent Native robot default composition",
    )
    baselines.add_argument("--json", action="store_true")
    baselines.add_argument("--explain", action="store_true",
                           help="show how the default resolves and what each tool does")
    baselines.add_argument("--environment", metavar="KIND",
                           help="with --explain, show only this environment instance")
    run_commands = {
        "stop": "request SIGTERM for the exact run supervisor",
        "state": "verify and print the latest or one saved public policy state",
        "evaluate": "deterministically evaluate one completed trace",
        "trace-validate": "validate one canonical agent trace and artifact graph",
    }
    for name, help_text in run_commands.items():
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run_id")
    sub.choices["state"].add_argument("--step", type=int)
    internal = sub.add_parser(
        "_supervise",
        help="internal child-process entry; never invoke manually",
    )
    internal.add_argument("run_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if (routed := runtime_cli.route(values)) is not None:
        return runtime_cli.main(routed)
    args = build_parser().parse_args(values)
    try:
        if args.command == "run":
            from liteharness.orchestrator.launch.quickstart import command_run
            return command_run(args)
        if args.command == "doctor":
            from .doctor import command_doctor
            return command_doctor(args)
        if args.command in {"validate", "plan", "preflight"}:
            plan = resolve_run_spec(load_run_spec(args.run_spec))
            if args.command == "validate":
                print(json.dumps({"valid": True, "plan_id": plan["plan_id"], "plan_sha256": plan["plan_sha256"]}, indent=2))
            elif args.command == "plan":
                _display_plan(plan)
                print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                return 0 if _preflight(plan)["passed"] else 2
            return 0
        if args.command == "launch":
            return command_launch(args)
        if args.command == "retry":
            return command_retry(args)
        if args.command == "_supervise":
            return command_supervise(args.run_id)
        if args.command == "status":
            return command_status(args.run_id)
        if args.command == "workspace":
            print(json.dumps(paths.workspace_topology(), indent=2, sort_keys=True))
            return 0
        if args.command == "baselines":
            from liteharness.orchestrator.config.baseline_explain import command_baselines

            return command_baselines(args, paths.PROJECT_ROOT)
        if args.command == "providers":
            profiles = load_builtin_provider_profiles()
            if args.json:
                print(json.dumps(
                    profiles, ensure_ascii=False, indent=2, sort_keys=True,
                ))
            else:
                for profile_id, profile in profiles.items():
                    print(
                        f"{profile_id}\tprotocol={profile['protocol']}"
                        f"\tmodel={profile['model']}"
                        f"\tadmission={profile.get('admission', 'unspecified')}"
                        f"\tusage={profile.get('usage_scope', 'unspecified')}"
                        f"\timages={str(profile['supports_images']).lower()}"
                    )
            return 0
        if args.command == "stop":
            return command_stop(args.run_id)
        root = _run_root(args.run_id)
        if args.command == "state":
            verification = verify_policy_state(root)
            if verification["status"] != "valid":
                raise RuntimeError(
                    "invalid policy-state evidence: " + ", ".join(verification["errors"])
                )
            print(json.dumps(
                load_policy_state(root, args.step),
                ensure_ascii=False, indent=2, sort_keys=True,
            ))
        elif args.command == "evaluate":
            print(json.dumps(evaluate(root), ensure_ascii=False, indent=2, sort_keys=True))
        elif args.command == "trace-validate":
            verification = verify_agent_trace(root)
            print(json.dumps(verification, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if verification["status"] == "valid" else 2
        return 0
    except (
        RunSpecError, EvaluationError, PolicyStateError, RuntimeError, ValueError,
        OSError, json.JSONDecodeError, TrajectoryError,
    ) as exc:
        print(f"liteharness: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
