"""Render LIBERO camera observations only when they are read (LITEHARNESS_LIBERO_LAZY_RENDER=1 in the slot's worker_environment).

robosuite renders every camera observable once per control step, right after the first physics substep, and the
Session reads the images only when it builds a policy observation (about ten times per episode of thousands of control
steps). With this installed the two RGB camera sensors copy the MjData the renderer would have drawn (mj_copyData,
~1 ms) and return a placeholder; render() later draws both cameras from that copy with the environment's own renderer
and sensor closures, so the images are the ones the per-step path would have produced (same MjData contents, same
context), and the live simulation is never touched."""
from __future__ import annotations
import types

# mujoco / robosuite are imported where they are used: this module is imported by direct.py in the orchestrator
# environment too, which has neither (the simulator worker's LIBERO venv has both).

ATTR = "harness_lazy_render"


def enabled() -> bool:
    """The switch is read inside the simulator worker (worker_environment of the slot)."""
    import os
    return os.environ.get("LITEHARNESS_LIBERO_LAZY_RENDER") == "1"


def attach(robosuite_env) -> None:
    """Install (or re-install after a reset) on the robosuite environment unless execution capture turned it off."""
    if getattr(robosuite_env, ATTR + "_off", False):
        return
    current = getattr(robosuite_env, ATTR, None)
    if current is None:
        setattr(robosuite_env, ATTR, LazyCameraRender(robosuite_env))
    else:
        current.install()


def images_for(robosuite_env, raw: dict) -> dict:
    """``raw`` with the camera images of its control step when lazy rendering is installed, else ``raw`` itself."""
    current = getattr(robosuite_env, ATTR, None)
    if current is None or current.disabled or not current.originals:
        return raw
    return {**raw, **current.render()}


def disable(robosuite_env) -> None:
    """Execution capture reads every step's images: put the per-step sensors back for the rest of the worker's life."""
    if robosuite_env is None:
        return
    setattr(robosuite_env, ATTR + "_off", True)   # also blocks a later attach (capture init may precede the first reset)
    current = getattr(robosuite_env, ATTR, None)
    if current is not None:
        current.uninstall()
        current.disabled = True


class LazyCameraRender:
    def __init__(self, robosuite_env) -> None:
        self.env = robosuite_env
        self.originals: dict[str, object] = {}
        self.snapshot = None
        self.pending = False
        self.images: dict | None = None
        self.copies = 0
        self.renders = 0
        self.disabled = False
        self.install()

    def install(self) -> None:
        """(Re)place the RGB camera sensors; call after every reset of the robosuite environment (a hard reset puts the
        original sensors back and builds a new MjModel)."""
        import mujoco
        env = self.env
        self.snapshot = mujoco.MjData(env.sim.model._model)
        self.pending = False
        self.images = None
        self.originals = {}
        for cam, h, w in zip(env.camera_names, env.camera_heights, env.camera_widths):
            name = f"{cam}_image"
            current = env._observables[name]._sensor
            if getattr(current, "_lazy_render", False):
                current = current._original
            self.originals[name] = current
            env.modify_observable(name, "sensor", self._lazy_sensor(name, current, int(h), int(w)))

    def _lazy_sensor(self, name, original, h, w):
        import mujoco
        import numpy as np
        from robosuite.utils.observables import sensor

        @sensor(modality="image")
        def lazy(obs_cache):
            mujoco.mj_copyData(self.snapshot, self.env.sim.model._model, self.env.sim.data._data)
            self.pending = True
            self.copies += 1
            return np.zeros((h, w, 3), dtype=np.uint8)
        lazy._lazy_render = True
        lazy._original = original
        return lazy

    def render(self) -> dict:
        """The camera images (RGB and depth keys) of the most recent control step, rendered once."""
        if self.pending or self.images is None:
            import mujoco
            import numpy as np
            sim = self.env.sim
            if self.images is None and not self.pending:   # nothing stepped since install: draw the live state
                mujoco.mj_copyData(self.snapshot, sim.model._model, sim.data._data)
            context = sim._render_context_offscreen
            live = context.data
            context.data = types.SimpleNamespace(_data=self.snapshot)
            out: dict = {}
            try:
                for name, original in self.originals.items():
                    cache: dict = {}
                    out[name] = np.array(original(cache))
                    out.update({k: np.array(v) for k, v in cache.items()})
            finally:
                context.data = live
            self.images = out
            self.pending = False
            self.renders += 1
        return dict(self.images)

    def uninstall(self) -> None:
        for name, original in self.originals.items():
            self.env.modify_observable(name, "sensor", original)
        self.originals = {}
