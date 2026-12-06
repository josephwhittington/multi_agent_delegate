"""Provider adapters, model registry and remote policy (W1; see docs/providers.md)."""

from ._http import is_loopback_url
from .agy import AgyProvider
from .factory import build_providers, close_providers
from .ollama import LoadedModel, OllamaProvider
from .openai_compat import OpenAICompatProvider
from .policy import authorize_remote, is_remote_authorized
from .registry import (
    UNKNOWN_CONCURRENCY,
    UNKNOWN_CONTEXT_CAP,
    UNKNOWN_RANK,
    ModelRegistry,
    ProvisionalProfile,
    load_default_profiles,
)

__all__ = [
    "UNKNOWN_CONCURRENCY",
    "UNKNOWN_CONTEXT_CAP",
    "UNKNOWN_RANK",
    "AgyProvider",
    "LoadedModel",
    "ModelRegistry",
    "OllamaProvider",
    "OpenAICompatProvider",
    "ProvisionalProfile",
    "authorize_remote",
    "build_providers",
    "close_providers",
    "is_loopback_url",
    "is_remote_authorized",
    "load_default_profiles",
]
