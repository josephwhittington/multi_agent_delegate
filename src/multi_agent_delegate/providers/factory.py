"""Builds provider adapters from ``AppConfig`` (the service wires the result)."""

from __future__ import annotations

import httpx

from multi_agent_delegate.contracts import AppConfig, Clock, DelegateError, ErrorCode, Provider, SlotLeaser

from .agy import AgyProvider
from .copilot import CopilotProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider


def build_providers(
    config: AppConfig,
    client: httpx.AsyncClient | None = None,
    clock: Clock | None = None,
    *,
    leaser: SlotLeaser | None = None,
    _agy_argv_prefix: list[str] | None = None,
    _copilot_argv_prefix: list[str] | None = None,
) -> list[Provider]:
    """One adapter per enabled ``ProviderSpec``, in config order.

    With ``client=None`` each provider owns a private ``httpx.AsyncClient`` (closed by its
    ``aclose()``); a supplied client is shared and stays owned by the caller. Raises
    ACCESS_DENIED for a non-loopback ``base_url`` without ``remote=true``. ``leaser`` gives
    subscription-backed agent workers (AGY) cross-process slots and persisted quota state.
    ``_agy_argv_prefix`` is a test seam (a fake CLI); configuration cannot reach it.
    """
    providers: list[Provider] = []
    for spec in config.providers:
        if not spec.enabled:
            continue
        if spec.kind == "ollama":
            providers.append(OllamaProvider(spec, client, clock))
        elif spec.kind == "openai_compat":
            profiles = [m for m in config.models if m.provider_id == spec.id]
            providers.append(OpenAICompatProvider(spec, client, clock, profiles=profiles))
        elif spec.kind == "agy":
            providers.append(AgyProvider(spec, clock, leaser=leaser, _argv_prefix=_agy_argv_prefix))
        elif spec.kind == "copilot":
            providers.append(CopilotProvider(spec, clock, leaser=leaser, _argv_prefix=_copilot_argv_prefix))
        else:  # pragma: no cover - Literal-typed, unreachable with validated config
            raise DelegateError(ErrorCode.INVALID_INPUT, f"unknown provider kind for {spec.id!r}")
    return providers


async def close_providers(providers: list[Provider]) -> None:
    """Close clients owned by providers built here (no-op for shared clients)."""
    for p in providers:
        aclose = getattr(p, "aclose", None)
        if aclose is not None:
            await aclose()
