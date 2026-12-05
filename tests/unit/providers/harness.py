"""Per-adapter wire fixtures so one contract suite can drive every backend identically."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
import respx

from multi_agent_delegate.contracts import (
    ChatMessage,
    Clock,
    InferenceRequest,
    ModelCapabilities,
    ModelProfile,
    Provider,
    ProviderSpec,
)
from multi_agent_delegate.providers import OllamaProvider, OpenAICompatProvider

SECRET = "SECRET-PROMPT-TEXT-do-not-leak"
MODEL = "m1"


def make_request(**kw: Any) -> InferenceRequest:
    base: dict[str, Any] = {
        "model_id": MODEL,
        "messages": (ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content=SECRET)),
        "context_tokens": 4096,
        "max_output_tokens": 256,
        "correlation_id": "corr-1",
    }
    base.update(kw)
    return InferenceRequest(**base)


@dataclass
class Harness:
    name: str
    kind: str
    base_url: str
    list_path: str
    chat_path: str
    list_payload: dict[str, Any]
    chat_ok: dict[str, Any]
    chat_no_usage: dict[str, Any]
    #: (status, body) the server returns when the prompt exceeds its context window.
    overflow: tuple[int, dict[str, Any]]
    #: (status, body) for an unknown model.
    missing: tuple[int, dict[str, Any]]
    build_fn: Callable[[ProviderSpec, httpx.AsyncClient, Clock], Provider]
    extra_routes: Callable[[respx.MockRouter], None]

    def spec(self, **kw: Any) -> ProviderSpec:
        args: dict[str, Any] = {"id": f"{self.name}-p", "kind": self.kind, "base_url": self.base_url}
        args.update(kw)
        return ProviderSpec(**args)

    def build(self, client: httpx.AsyncClient, clock: Clock, **spec_kw: Any) -> Provider:
        return self.build_fn(self.spec(**spec_kw), client, clock)

    def chat_route(self, router: respx.MockRouter) -> respx.Route:
        return router.post(self.base_url + self.chat_path)


def _ollama_extra(router: respx.MockRouter) -> None:
    base = "http://127.0.0.1:11434"
    router.get(base + "/api/version").respond(200, json={"version": "0.40.21"})
    router.get(base + "/api/ps").respond(200, json={"models": []})
    router.post(base + "/api/show").respond(404, json={"error": "model 'nope' not found"})


OLLAMA = Harness(
    name="ollama",
    kind="ollama",
    base_url="http://127.0.0.1:11434",
    list_path="/api/tags",
    chat_path="/api/chat",
    list_payload={
        "models": [
            {
                "name": MODEL,
                "digest": "abc123",
                "size": 2_500_000_000,
                "details": {"quantization_level": "Q4_K_M", "context_length": 8192},
                "capabilities": ["completion", "tools"],
            }
        ]
    },
    chat_ok={
        "model": MODEL,
        "message": {"role": "assistant", "content": "hi"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 7,
        "prompt_eval_duration": 2_000_000,
        "eval_duration": 5_000_000,
    },
    chat_no_usage={"model": MODEL, "message": {"role": "assistant", "content": "hi"}, "done": True},
    overflow=(400, {"error": "input length exceeds the context length"}),
    missing=(404, {"error": f"model 'nope' not found, try pulling it first; prompt was {SECRET}"}),
    build_fn=lambda spec, client, clock: OllamaProvider(spec, client, clock),
    extra_routes=_ollama_extra,
)

_OAI_PROFILE = ModelProfile(
    provider_id="openai-p",
    model_id=MODEL,
    capabilities=ModelCapabilities(structured_output=True, tools=True, max_context_tokens=8192),
)

OPENAI = Harness(
    name="openai",
    kind="openai_compat",
    base_url="http://127.0.0.1:1234",
    list_path="/v1/models",
    chat_path="/v1/chat/completions",
    list_payload={"object": "list", "data": [{"id": MODEL, "object": "model"}]},
    chat_ok={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        "timings": {"prompt_ms": 2.0, "predicted_ms": 5.0},
    },
    chat_no_usage={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]
    },
    overflow=(
        400,
        {
            "error": {
                "code": 400,
                "message": "the request exceeds the available context size, try increasing it",
                "type": "exceed_context_size_error",
            }
        },
    ),
    missing=(404, {"error": {"message": f"model 'nope' not found ({SECRET})", "type": "invalid_request_error"}}),
    build_fn=lambda spec, client, clock: OpenAICompatProvider(spec, client, clock, profiles=[_OAI_PROFILE]),
    extra_routes=lambda router: None,
)

HARNESSES = [OLLAMA, OPENAI]
