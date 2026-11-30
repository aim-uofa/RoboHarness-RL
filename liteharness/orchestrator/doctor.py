"""Read-only setup checks; never display credential values or start a simulator."""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

SIMULATORS = {
    "robotwin": ("ROBOTWIN_PYTHON", "sapien", ("ROBOTWIN_ROOT",)),
    "libero_pro": ("LIBERO_PRO_PYTHON", "libero", ("LIBERO_PRO_ROOT", "LIBERO_PRO_DATA_ROOT")),
}

EXPECTED = {'window_exact_tail_action_steps': 3, 'window_digest_max_chars': 900,
            'window_read_only_tail_per_step': 2, 'window_observation_max_chars': 2500,
            'window_attempt_ledger_lines': 20, 'inline_media_tail_action_steps': 2}


def check_configuration(root=None):
    """Check backend settings and active memory against Appendix B.4."""
    from ..agent.context import window_projection as active_memory
    from ..agent.composition.prompts import prompt_profiles

    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    config = json.loads((root / 'liteharness/policy/baseline.json').read_text())
    def find(value):
        if isinstance(value, dict):
            if 'window_exact_tail_action_steps' in value: return value
            for child in value.values():
                result = find(child)
                if result is not None: return result
        return None
    memory = find(config)
    if memory is None: raise ValueError('Missing hierarchical memory configuration')
    for key, expected in EXPECTED.items():
        if memory.get(key) != expected: raise ValueError(f'{key}: expected {expected}, got {memory.get(key)}')
    if active_memory.WINDOW_IMAGE_CAP != 24:
        raise ValueError('Expected LiteHarness image cap 24')
    for profile in ['student_v2', 'student_libero_v1']:
        if profile not in prompt_profiles.PREFIX_PROFILES:
            raise ValueError(f'Missing LiteHarness context profile: {profile}')
        for name in ('system', 'rules'):
            path = root / 'liteharness/policy/prompts' / profile / f'{name}.md'
            if not path.is_file() or not path.read_text(encoding='utf-8').strip():
                raise ValueError(f'Missing LiteHarness student text: {profile}/{name}.md')
    return memory


def report(environment: str = "synthetic") -> dict:
    try:
        version = importlib.metadata.version("roboharness-rl")
    except importlib.metadata.PackageNotFoundError:
        version = "source checkout (not installed)"
    checks = [{"check": "python", "passed": sys.version_info >= (3, 11),
               "detail": platform.python_version()}]
    try:
        check_configuration()
        checks.append({"check": "paper_configuration", "passed": True,
                       "detail": "Backend configuration matches the LiteHarness paper profile"})
    except (ImportError, OSError, ValueError) as exc:
        checks.append({"check": "paper_configuration", "passed": False, "detail": str(exc)})
    try:
        from ..agent.context.native import NativeContextPipeline
        from ..runtime import source_identity
        identity = source_identity()
        checks.append({"check": "packaged_runtime", "passed": True,
                       "detail": "Native imports verified; live source_identity: " + identity})
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        checks.append({"check": "packaged_runtime", "passed": False, "detail": str(exc)})
    credentials = {name: bool(os.environ.get(name)) for name in (
        "LITEHARNESS_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NATIVE_MODEL_API_KEY",
        "DEEPSEEK_LOW_API_KEY", "DEEPSEEK_API_KEY",
    )}
    optional = {"credentials_present": credentials,
                "ffmpeg": bool(shutil.which("ffmpeg")),
                "egl_library": bool(ctypes.util.find_library("EGL")),
                "vulkan_library": bool(ctypes.util.find_library("vulkan"))}
    gpu = shutil.which("nvidia-smi")
    optional["nvidia_smi"] = bool(gpu)
    if environment != "synthetic":
        var, module, asset_vars = SIMULATORS[environment]
        interpreter = os.environ.get(var, "")
        present = bool(interpreter and Path(interpreter).is_file())
        detail = f"Set {var} to the isolated simulator interpreter"
        if present:
            discovery = "import importlib.util; "
            if environment == "libero_pro" and os.environ.get("LIBERO_PRO_ROOT"):
                source = str(Path(os.environ["LIBERO_PRO_ROOT"]) / "libero")
                discovery += "import sys; sys.path.insert(0, " + repr(source) + "); "
            try:
                probe = subprocess.run([interpreter, "-c",
                    discovery + "raise SystemExit(0 if importlib.util.find_spec("
                    + repr(module) + ") else 1)"], capture_output=True, timeout=15,
                    env={k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}})
                present = probe.returncode == 0
                detail = f"{module}: {'discoverable' if present else 'missing'}; simulator not started"
            except (OSError, subprocess.TimeoutExpired):
                present = False
                detail = f"{var} probe failed or timed out"
        checks.append({"check": var, "passed": present, "detail": detail})
        for var in asset_vars:
            value = os.environ.get(var, "")
            checks.append({"check": var, "passed": bool(value and Path(value).is_dir()),
                           "detail": "directory exists" if value and Path(value).is_dir() else "unset or missing"})
        gpu_ready = False
        if gpu:
            try:
                probe = subprocess.run([gpu, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=5)
                optional["gpus"] = probe.stdout.strip().splitlines() if probe.returncode == 0 else []
                gpu_ready = bool(optional["gpus"])
            except (OSError, subprocess.TimeoutExpired):
                optional["gpus"] = []
        checks.append({"check": "nvidia_driver", "passed": gpu_ready,
                       "detail": "visible GPUs discovered" if gpu_ready else "no GPU discovered by nvidia-smi"})
    return {"runtime_version": version, "platform": platform.system(), "environment": environment,
            "passed": all(item["passed"] for item in checks), "checks": checks,
            "optional": optional,
            "note": "Discovery checks only. Launch preflight verifies exact sources, assets, services and qualification."}


def command_doctor(args: argparse.Namespace) -> int:
    result = report(args.env)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"LiteHarness {result['runtime_version']} · Python {platform.python_version()} · {result['platform']}")
        for item in result["checks"]:
            print(f"[{'PASS' if item['passed'] else 'FAIL'}] {item['check']}: {item['detail']}")
        print("Credentials present: " + ", ".join(k for k, v in result["optional"]["credentials_present"].items() if v)
              if any(result["optional"]["credentials_present"].values()) else "Credentials present: none")
        print(result["note"])
    return 0 if result["passed"] else 1
