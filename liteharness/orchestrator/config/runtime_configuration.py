# SPDX-License-Identifier: Apache-2.0
"""Model bindings and library paths shared by headless GPU entry points.

Extracted from the derived local/setup helpers; no installer or UI is imported.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Mapping

DEFAULT_PROVIDER_PROFILE = "qwen9b_proxy_v1"
SYSTEM_LIBRARY_DIR = "syslibs/usr/lib/x86_64-linux-gnu"

def provider_environment(values: Mapping[str, str], profile: str | None = None) -> dict[str, str]:
    """Default Provider bindings: selected endpoint and the existing key alias.

    Preflight's ``provider_marker`` needs the base URL as well as the key; an
    unset URL defaults to the default profile's own endpoint, so it can never
    point anywhere else. A set URL is kept and checked as configured.
    """
    from liteharness.orchestrator.config.run_spec_inputs import provider_policy

    selected = profile or DEFAULT_PROVIDER_PROFILE
    policy = provider_policy(selected)
    result: dict[str, str] = {}
    if not values.get(policy["base_url_env"]):
        result[policy["base_url_env"]] = policy["endpoint"]
    if (selected == DEFAULT_PROVIDER_PROFILE
            and not values.get("DEEPSEEK_LOW_API_KEY") and values.get("DEEPSEEK_API_KEY")):
        result["DEEPSEEK_LOW_API_KEY"] = values["DEEPSEEK_API_KEY"]
    return result

def provider_check(values: Mapping[str, str], profile: str | None = None) -> dict[str, Any]:
    """Launch preflight's offline ``provider_marker`` configuration check on ``values``."""
    from liteharness.orchestrator.launch.preflight import provider_marker_configuration
    from liteharness.orchestrator.config.run_spec_inputs import provider_policy

    selected = profile or DEFAULT_PROVIDER_PROFILE
    policy = provider_policy(selected)
    passed, detail = provider_marker_configuration(policy, values)
    return {"name": "provider_marker_configuration", "passed": passed,
            "detail": {**detail, "profile": selected,
                       "live_probe": "launch preflight"}}

def add_library_path(environ, prefix: Path) -> None:
    """Prepend the prefix's unpacked system libraries to ``environ``'s LD_LIBRARY_PATH when present."""
    local = str(prefix / SYSTEM_LIBRARY_DIR)
    current = environ.get("LD_LIBRARY_PATH", "")
    if (prefix / SYSTEM_LIBRARY_DIR).is_dir() and local not in current.split(os.pathsep):
        environ["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (local, current)))
