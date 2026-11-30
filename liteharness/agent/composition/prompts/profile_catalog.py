"""Registered self-contained tool surfaces, re-exported by tool_surface."""

from pathlib import Path

PROFILE_ROOT = Path(__file__).resolve().parents[3] / "policy" / "tool_surfaces"
PROFILE_CATALOG = {
    "robotwin_toolchain_b2_closed_noservo_v2": PROFILE_ROOT / "robotwin.json",
    "libero_placement_direct_overhead_v1": PROFILE_ROOT / "libero.json",
    "native_atomic_causal_v1": PROFILE_ROOT / "synthetic.json",
    "robot_runtime_v2": PROFILE_ROOT / "robot_runtime.json",
    "robot_runtime_v1": PROFILE_ROOT / "robot_runtime_v1.json",
}
