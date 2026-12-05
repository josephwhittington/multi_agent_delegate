"""Ollama adapter (spec §5).

Endpoints: ``/api/version`` (health), ``/api/tags`` (discovery), ``/api/show`` (metadata), ``/api/ps``
(loaded models and VRAM placement), ``/api/chat`` (inference). Models are never pulled. Capabilities
come only from server metadata, never from model names.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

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
    TokenCountSource,
    Usage,
)

from ._http import HttpProviderBase, as_dict, as_int, bad_output, classify_http_error, ns_to_ms

#: Output cap reported when metadata says nothing about output length (ModelCapabilities default).
DEFAULT_MAX_OUTPUT_TOKENS = ModelCapabilities().max_output_tokens


@dataclass(frozen=True)
class LoadedModel:
    """One entry of ``/api/ps``. ``size_bytes`` is the runtime footprint Ollama reports (weights +
    KV + scratch), ``size_vram_bytes`` the part resident on the GPU."""

    name: str
    size_bytes: int | None
    size_vram_bytes: int | None
    context_length: int | None = None
    digest: str | None = None

    @property
    def gpu_fraction(self) -> float | None:
        if not self.size_bytes or self.size_vram_bytes is None:
            return None
        return min(1.0, self.size_vram_bytes / self.size_bytes)

    @property
    def placement(self) -> Literal["gpu", "cpu", "split", "unknown"]:
        frac = self.gpu_fraction
        if frac is None:
            return "unknown"
        if frac >= 0.999:
            return "gpu"
        if frac <= 0.001:
            return "cpu"
        return "split"


def capabilities_from_metadata(capabilities: Any, context_length: Any) -> ModelCapabilities:
    """Build capabilities from Ollama metadata only. Missing metadata yields conservative defaults.

    Ollama enforces ``format`` (JSON schema) with a grammar for any model that reports the
    ``completion`` capability, so that capability is what enables structured output here.
    """
    caps = {c for c in capabilities if isinstance(c, str)} if isinstance(capabilities, list) else set()
    ctx = as_int(context_length)
    defaults = ModelCapabilities()
    max_ctx = ctx if ctx else defaults.max_context_tokens
    return ModelCapabilities(
        structured_output="completion" in caps,
        tools="tools" in caps,
        vision="vision" in caps,
        max_context_tokens=max_ctx,
        max_output_tokens=min(DEFAULT_MAX_OUTPUT_TOKENS, max_ctx),
    )


def _context_from_model_info(model_info: Any) -> int | None:
    if not isinstance(model_info, dict):
        return None
    arch = model_info.get("general.architecture")
    if isinstance(arch, str):
        value = as_int(model_info.get(f"{arch}.context_length"))
        if value:
            return value
    for key, value in model_info.items():
        if isinstance(key, str) and key.endswith(".context_length") and as_int(value):
            return as_int(value)
    return None


class OllamaProvider(HttpProviderBase):
    """``contracts.Provider`` for a local Ollama daemon."""

    def __init__(
        self,
        spec: ProviderSpec,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
    ) -> None:
        if spec.kind != "ollama":
            raise DelegateError(ErrorCode.INVALID_INPUT, f"provider {spec.id!r} is not an ollama provider")
        super().__init__(spec, client, clock)
        self._caps: dict[str, ModelCapabilities] = {}
        self._digests: dict[str, str] = {}
        self._quant: dict[str, str] = {}

    # ------------------------------------------------------------ discovery

    async def list_models(self) -> Sequence[ModelProfile]:
        data = await self._request("GET", "/api/tags")
        entries = data.get("models") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise bad_output(self.provider_id, "unexpected /api/tags payload")
        named = [(e, n) for e in entries if isinstance(e, dict) and (n := e.get("name") or e.get("model"))]
        for entry, name in named:
            if "capabilities" in entry:  # newer Ollama reports metadata in /api/tags: always fresh
                ctx = as_dict(entry.get("details")).get("context_length")
                self._caps[name] = capabilities_from_metadata(entry.get("capabilities"), ctx)
        # Older daemons: one /api/show per model not yet known. Failures fall back to conservative
        # defaults for this listing only (not cached), so a transient error is retried next time.
        need_show = [n for _, n in named if n not in self._caps]
        await asyncio.gather(*(self._show_or_default(n) for n in need_show))
        profiles = []
        for entry, name in named:
            details = as_dict(entry.get("details"))
            digest = entry.get("digest")
            if isinstance(digest, str) and digest:
                self._digests[name] = digest
            quant = details.get("quantization_level")
            if isinstance(quant, str) and quant:
                self._quant[name] = quant
            profiles.append(
                ModelProfile(
                    provider_id=self.provider_id,
                    model_id=str(name),
                    digest=self._digests.get(name),
                    quantization=self._quant.get(name),
                    capabilities=self._caps.get(name, ModelCapabilities()),
                    # Disk size of the weights file; runtime memory (KV cache, scratch) is extra.
                    estimated_weights_bytes=as_int(entry.get("size")),
                    remote=self.remote,
                )
            )
        return profiles

    async def _show_or_default(self, model_id: str) -> None:
        """Populate the capability cache via ``/api/show``; swallow per-model failures."""
        with contextlib.suppress(DelegateError):
            await self.capabilities(model_id)

    async def capabilities(self, model_id: str) -> ModelCapabilities:
        cached = self._caps.get(model_id)
        if cached is not None:
            return cached
        data = await self._request("POST", "/api/show", json_body={"model": model_id}, model_id=model_id)
        if not isinstance(data, dict):
            raise bad_output(self.provider_id, "unexpected /api/show payload")
        details = as_dict(data.get("details"))
        ctx = _context_from_model_info(data.get("model_info")) or as_int(details.get("context_length"))
        caps = capabilities_from_metadata(data.get("capabilities"), ctx)
        quant = details.get("quantization_level")
        if isinstance(quant, str) and quant:
            self._quant[model_id] = quant
        self._caps[model_id] = caps
        return caps

    async def running_models(self) -> list[LoadedModel]:
        """``/api/ps``: models currently loaded and how much of each sits in VRAM."""
        data = await self._request("GET", "/api/ps", http_timeout=self._health_timeout)
        entries = data.get("models") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise bad_output(self.provider_id, "unexpected /api/ps payload")
        loaded = []
        for e in entries:
            if not isinstance(e, dict) or not (name := e.get("name") or e.get("model")):
                continue
            digest = e.get("digest")
            loaded.append(
                LoadedModel(
                    name=str(name),
                    size_bytes=as_int(e.get("size")),
                    size_vram_bytes=as_int(e.get("size_vram")),
                    context_length=as_int(e.get("context_length")),
                    digest=digest if isinstance(digest, str) else None,
                )
            )
        return loaded

    async def health(self) -> ProviderHealth:
        start = self._clock.monotonic()
        try:
            data = await self._request("GET", "/api/version", http_timeout=self._health_timeout)
        except DelegateError as exc:
            return ProviderHealth(provider_id=self.provider_id, healthy=False, detail=exc.safe_message)
        version = data.get("version") if isinstance(data, dict) else None
        if not isinstance(version, str):
            return ProviderHealth(provider_id=self.provider_id, healthy=False, detail="unexpected /api/version payload")
        latency_ms = (self._clock.monotonic() - start) * 1000.0
        detail = f"ok in {latency_ms:.0f} ms"
        try:
            loaded = tuple(m.name for m in await self.running_models())
        except DelegateError as exc:
            loaded = ()
            detail += f"; loaded models unknown ({exc.code.value})"
        return ProviderHealth(
            provider_id=self.provider_id, healthy=True, detail=detail, version=version, loaded_models=loaded
        )

    # ------------------------------------------------------------ inference

    def _chat_body(self, request: InferenceRequest) -> dict[str, Any]:
        options: dict[str, Any] = {
            "num_ctx": request.context_tokens,
            "num_predict": request.max_output_tokens,
            "temperature": request.temperature,
        }
        if request.seed is not None:
            options["seed"] = request.seed
        if request.stop:
            options["stop"] = list(request.stop)
        body: dict[str, Any] = {
            "model": request.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": False,
            "options": options,
        }
        if request.json_schema is not None:
            body["format"] = request.json_schema
        if self._spec.think != "model_default":
            body["think"] = self._spec.think == "on"
        return body

    async def generate(self, request: InferenceRequest, cancellation: CancellationToken) -> InferenceResponse:
        cancellation.raise_if_cancelled()
        self._preflight(request)
        data = await self._request(
            "POST",
            "/api/chat",
            json_body=self._chat_body(request),
            cancellation=cancellation,
            model_id=request.model_id,
        )
        return self._parse_chat(request, data)

    def _parse_chat(self, request: InferenceRequest, data: Any) -> InferenceResponse:
        if not isinstance(data, dict):
            raise bad_output(self.provider_id, "unexpected /api/chat payload")
        if "error" in data:
            raise classify_http_error(self.provider_id, 500, json.dumps(data).encode(), request.model_id)
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise bad_output(self.provider_id, "chat response has no message content")
        if data.get("done") is not True:
            raise bad_output(self.provider_id, "chat response incomplete")
        input_tokens = as_int(data.get("prompt_eval_count"))
        output_tokens = as_int(data.get("eval_count"))
        known = input_tokens is not None or output_tokens is not None
        return InferenceResponse(
            text=content,
            model_id=request.model_id,
            model_digest=self._digests.get(request.model_id),
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                token_count_source=TokenCountSource.PROVIDER if known else TokenCountSource.UNAVAILABLE,
            ),
            prefill_ms=ns_to_ms(data.get("prompt_eval_duration")),
            generation_ms=ns_to_ms(data.get("eval_duration")),
            finish_reason="length" if data.get("done_reason") == "length" else "stop",
        )
