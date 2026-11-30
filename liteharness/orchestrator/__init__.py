"""Lazy public façade for trusted episode orchestration."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "EpisodeCoordinator": (".launch.coordinator", "EpisodeCoordinator"),
    "SupervisorError": (".launch.coordinator", "SupervisorError"),
    "run_episode": (".launch.coordinator", "run_episode"),
    "HarnessFault": (".launch.faults", "HarnessFault"),
    "HarnessFaultError": (".launch.faults", "HarnessFaultError"),
    "classify_harness_fault": (".launch.faults", "classify_harness_fault"),
    "EpisodeInteractionState": (".launch.interaction", "EpisodeInteractionState"),
    "InteractionStateError": (".launch.interaction", "InteractionStateError"),
    "HarnessLiveEvent": (".launch.live", "HarnessLiveEvent"),
    "LiveInteractionPort": (".launch.live", "LiveInteractionPort"),
    "NullLiveInteractionPort": (".launch.live", "NullLiveInteractionPort"),
    "TerminationAuthority": (".episode.termination", "TerminationAuthority"),
    "TerminationDecision": (".episode.termination", "TerminationDecision"),
    "policy_outcome_decision": (".episode.termination", "policy_outcome_decision"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
