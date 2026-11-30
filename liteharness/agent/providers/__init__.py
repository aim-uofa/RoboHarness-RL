"""Provider adapters and source-tracked qualification profiles."""

from .continuation import (
    PROVIDER_CONTINUATION_MESSAGE_KEY,
    PROVIDER_CONTINUATION_STATE_SCHEMA,
    ProviderContinuationState,
)
from .native import (
    FakeProvider,
    OpenAICompatibleProvider,
    build_native_provider,
)
from .profiles import (
    BUILTIN_PROVIDER_CATALOG,
    NativeProviderProfileError,
    load_builtin_provider_profiles,
    load_provider_profiles,
    probe_native_provider,
    select_provider_profile,
)

__all__ = [
    "BUILTIN_PROVIDER_CATALOG",
    "FakeProvider",
    "NativeProviderProfileError",
    "OpenAICompatibleProvider",
    "PROVIDER_CONTINUATION_MESSAGE_KEY",
    "PROVIDER_CONTINUATION_STATE_SCHEMA",
    "ProviderContinuationState",
    "build_native_provider",
    "load_builtin_provider_profiles",
    "load_provider_profiles",
    "probe_native_provider",
    "select_provider_profile",
]
