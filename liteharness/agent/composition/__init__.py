"""Public composition boundary for policy sources, tools and inspection."""

from .inspection import (
    SCHEMA as CONFIG_INSPECTION_SCHEMA,
    compiled_policy_paths,
    inspect_policy_configuration,
    inspect_run_configuration,
)
from .policy import (
    LEGACY_CHANNELS,
    POLICY_CONTEXT_V3_SCHEMA,
    V2_CHANNELS,
    V3_CHANNELS,
    PolicyCompositionError,
    materialize_policy,
)
from .tool_surface import (
    PROFILE_CATALOG,
    PROFILE_ROOT,
    PROFILE_SCHEMA,
    RESOLVED_SCHEMA,
    TOOL_HELP_CONTRACT_CAPABILITY,
    TOOL_HELP_DESCRIPTION_MARKERS,
    ResolvedToolSurface,
    ToolSurfaceError,
    canonical_sha256,
    compose_tool_definitions,
    file_sha256,
    resolve_tool_surface,
    validate_tool_help_contract,
    validate_schema_instance,
)

__all__ = [
    "CONFIG_INSPECTION_SCHEMA",
    "LEGACY_CHANNELS",
    "POLICY_CONTEXT_V3_SCHEMA",
    "PROFILE_CATALOG",
    "PROFILE_ROOT",
    "PROFILE_SCHEMA",
    "PolicyCompositionError",
    "RESOLVED_SCHEMA",
    "ResolvedToolSurface",
    "ToolSurfaceError",
    "TOOL_HELP_CONTRACT_CAPABILITY",
    "TOOL_HELP_DESCRIPTION_MARKERS",
    "V2_CHANNELS",
    "V3_CHANNELS",
    "canonical_sha256",
    "compiled_policy_paths",
    "compose_tool_definitions",
    "file_sha256",
    "inspect_policy_configuration",
    "inspect_run_configuration",
    "materialize_policy",
    "resolve_tool_surface",
    "validate_tool_help_contract",
    "validate_schema_instance",
]
