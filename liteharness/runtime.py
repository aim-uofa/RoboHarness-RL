"""Packaged runtime layout shared by training and evaluation."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_SUBDIR = 'outputs/liteharness-interactive/runs'
QUALIFICATION_SUBDIR = 'outputs/runtime-v1/robotwin-evaluation/qualification'

def recording_tag(run_id):
    return f'liteharness_{run_id}_native'

def layout():
    return {'LITEHARNESS_RUNS_SUBDIR': RUNS_SUBDIR,
            'LITEHARNESS_QUALIFICATION_SUBDIR': QUALIFICATION_SUBDIR,
            'LITEHARNESS_HOSTS_RELATIVE': 'liteharness/orchestrator/config/single-gpu.yaml',
            'LITEHARNESS_ENTRYPOINT': 'liteharness/__main__.py'}


def source_identity(root=None):
    """Hash current Python and policy files; edits produce a new digest."""
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    package = root / "liteharness"
    files = sorted(
        (path for path in package.rglob("*")
         if path.is_file() and path.suffix in {".py", ".md", ".json", ".yaml"}),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not files:
        raise RuntimeError("Empty LiteHarness source tree")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def warmup_curobo(output_dir):
    """Warm up the packaged CuRobo worker before a LIBERO batch."""
    import os
    import time
    from .environment.controllers.curobo_motion import CuroboPlannerClient

    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    client = CuroboPlannerClient(python_executable=Path(os.environ['CUROBO_PYTHON']), curobo_root=Path(os.environ['CUROBO_ROOT']),
                                 required_revision='d64c4b005459db10c5dd867d8b30a87d5bda9bdb', output_root=out, device='cuda:0',
                                 request_timeout_s=float(os.environ.get('CUROBO_WARMUP_TIMEOUT_S', 1800)),
                                 environment_overrides={'CUDA_VISIBLE_DEVICES': '0', 'MUJOCO_EGL_DEVICE_ID': '0'})
    t0 = time.time()
    try:
        client.start(); print('READY after %.0f s' % (time.time() - t0), flush=True); code = 0
    except Exception as exc:
        print('FAILED after %.0f s: %s (worker log %s)' % (time.time() - t0, exc, out / 'worker.stderr.log'), flush=True); code = 1
    finally:
        client.close()
    return code
