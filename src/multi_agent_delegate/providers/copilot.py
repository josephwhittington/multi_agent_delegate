"""GitHub Copilot CLI worker (kind = "copilot"). C0 placeholder: frozen constructor and public
surface only; work package C1 replaces the body. Every call fails closed until then."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from multi_agent_delegate.contracts import (
    CancellationToken,
    Clock,
    DelegateError,
    ErrorCode,
    InferenceRequest,
    InferenceResponse,
    ModelCapabilities,
    ModelProfile,
    ProviderHealth,
    ProviderSpec,
    SlotLeaser,
    SystemClock,
)
from multi_agent_delegate.contracts.config import CopilotSpec
from multi_agent_delegate.contracts.models import QuotaObservation

__all__ = ["CopilotProvider"]


class CopilotProvider:
    """``contracts.Provider`` backed by the GitHub Copilot CLI (placeholder)."""

    def __init__(
        self,
        spec: ProviderSpec,
        clock: Clock | None = None,
        *,
        leaser: SlotLeaser | None = None,
        environ: Mapping[str, str] | None = None,
        _argv_prefix: Sequence[str] | None = None,
    ) -> None:
        if spec.kind != "copilot" or spec.copilot is None:
            raise DelegateError(ErrorCode.INVALID_INPUT, f"provider {spec.id!r} is not a copilot provider")
        self._spec = spec
        self._cfg: CopilotSpec = spec.copilot
        self._clock = clock or SystemClock()
        self._leaser = leaser
        self._environ = environ
        #: Test seam only (not reachable from configuration): e.g. ``(python, fake_copilot.py)``.
        self._argv_prefix = tuple(_argv_prefix) if _argv_prefix else (self._cfg.executable,)

    def __repr__(self) -> str:
        return f"CopilotProvider(id={self.provider_id!r})"

    @property
    def provider_id(self) -> str:
        return self._spec.id

    @property
    def remote(self) -> bool:
        return True

    @property
    def spec(self) -> ProviderSpec:
        return self._spec

    async def aclose(self) -> None:
        return None

    def quota_snapshot(self) -> QuotaObservation | None:
        return None

    async def list_models(self) -> Sequence[ModelProfile]:
        return ()

    async def capabilities(self, model_id: str) -> ModelCapabilities:
        raise DelegateError(ErrorCode.CLI_NOT_INSTALLED, f"{self.provider_id}: copilot worker not implemented")

    async def health(self) -> ProviderHealth:
        return ProviderHealth(provider_id=self.provider_id, healthy=False, detail="copilot worker not implemented")

    async def generate(self, request: InferenceRequest, cancellation: CancellationToken) -> InferenceResponse:
        raise DelegateError(ErrorCode.CLI_NOT_INSTALLED, f"{self.provider_id}: copilot worker not implemented")
