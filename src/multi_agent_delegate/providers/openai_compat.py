"""OpenAI-compatible adapter for LM Studio, llama.cpp ``llama-server`` and approved endpoints (spec §5).

Endpoint compatibility is not assumed to imply feature compatibility: structured output
(``response_format`` json_schema) is sent only when the configured ``ModelProfile`` says the model
supports it. The OpenAI wire API has no per-request context-window parameter, so
``InferenceRequest.context_tokens`` is enforced only by the pre-flight guard; the server's own
context setting (e.g. ``llama-server -c``) must be configured to match.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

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

from ._http import HttpProviderBase, as_dict, as_int, as_ms, bad_output, classify_http_error, read_api_key


class OpenAICompatProvider(HttpProviderBase):
    """``contracts.Provider`` for ``/v1/models`` + ``/v1/chat/completions`` servers.

    ``profiles`` are the configured ``ModelProfile`` entries for this provider (from
    ``AppConfig.models``); they are the only source of capabilities, since the OpenAI API exposes
    no model metadata. Unconfigured models get conservative defaults.
    """

    def __init__(
        self,
        spec: ProviderSpec,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
        profiles: Sequence[ModelProfile] = (),
    ) -> None:
        if spec.kind != "openai_compat":
            raise DelegateError(ErrorCode.INVALID_INPUT, f"provider {spec.id!r} is not an openai_compat provider")
        super().__init__(spec, client, clock)
        self._profiles = {p.model_id: p for p in profiles if p.provider_id == spec.id}
        self._known_ids: set[str] | None = None

    def _headers(self) -> dict[str, str]:
        key = read_api_key(self._spec.api_key_env)
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _profile_for(self, model_id: str) -> ModelProfile:
        configured = self._profiles.get(model_id)
        if configured is not None:
            return configured.model_copy(update={"remote": configured.remote or self.remote})
        return ModelProfile(provider_id=self.provider_id, model_id=model_id, remote=self.remote)

    async def _model_ids(self, *, http_timeout: httpx.Timeout | None = None) -> list[str]:
        data = await self._request("GET", "/v1/models", http_timeout=http_timeout)
        entries = data.get("data") if isinstance(data, dict) else None
        if not isinstance(entries, list):
            raise bad_output(self.provider_id, "unexpected /v1/models payload")
        ids = [str(e["id"]) for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"]]
        self._known_ids = set(ids)
        return ids

    async def list_models(self) -> Sequence[ModelProfile]:
        return [self._profile_for(mid) for mid in await self._model_ids()]

    async def capabilities(self, model_id: str) -> ModelCapabilities:
        if model_id in self._profiles:
            return self._profiles[model_id].capabilities
        known = self._known_ids if self._known_ids is not None else set(await self._model_ids())
        if model_id not in known:
            raise DelegateError(
                ErrorCode.MODEL_UNAVAILABLE, f"provider {self.provider_id!r}: model {model_id!r} not served"
            )
        return ModelCapabilities()

    async def health(self) -> ProviderHealth:
        start = self._clock.monotonic()
        try:
            ids = await self._model_ids(http_timeout=self._health_timeout)
        except DelegateError as exc:
            return ProviderHealth(provider_id=self.provider_id, healthy=False, detail=exc.safe_message)
        latency_ms = (self._clock.monotonic() - start) * 1000.0
        return ProviderHealth(
            provider_id=self.provider_id, healthy=True, detail=f"ok in {latency_ms:.0f} ms; {len(ids)} models listed"
        )

    def _chat_body(self, request: InferenceRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "stream": False,
        }
        if request.seed is not None:
            body["seed"] = request.seed
        if request.stop:
            body["stop"] = list(request.stop)
        if request.json_schema is not None and self._profile_for(request.model_id).capabilities.structured_output:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": request.json_schema},
            }
        return body

    async def generate(self, request: InferenceRequest, cancellation: CancellationToken) -> InferenceResponse:
        cancellation.raise_if_cancelled()
        self._preflight(request)
        data = await self._request(
            "POST",
            "/v1/chat/completions",
            json_body=self._chat_body(request),
            cancellation=cancellation,
            model_id=request.model_id,
        )
        return self._parse(request, data)

    def _parse(self, request: InferenceRequest, data: Any) -> InferenceResponse:
        if not isinstance(data, dict):
            raise bad_output(self.provider_id, "unexpected chat completion payload")
        if "error" in data:
            raise classify_http_error(self.provider_id, 500, json.dumps(data).encode(), request.model_id)
        choices = data.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise bad_output(self.provider_id, "chat completion has no message content")
        usage = self._usage(data.get("usage"))
        timings = as_dict(data.get("timings"))  # llama.cpp extension
        finish = first.get("finish_reason") if isinstance(first, dict) else None
        return InferenceResponse(
            text=content,
            model_id=request.model_id,
            model_digest=self._profile_for(request.model_id).digest,
            usage=usage,
            prefill_ms=as_ms(timings.get("prompt_ms")),
            generation_ms=as_ms(timings.get("predicted_ms")),
            finish_reason="length" if finish == "length" else "stop",
        )

    @staticmethod
    def _usage(raw: Any) -> Usage:
        if not isinstance(raw, dict):
            return Usage()
        details = raw.get("prompt_tokens_details")
        cached = as_int(details.get("cached_tokens")) if isinstance(details, dict) else None
        input_tokens = as_int(raw.get("prompt_tokens"))
        output_tokens = as_int(raw.get("completion_tokens"))
        known = input_tokens is not None or output_tokens is not None
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached,
            token_count_source=TokenCountSource.PROVIDER if known else TokenCountSource.UNAVAILABLE,
        )
