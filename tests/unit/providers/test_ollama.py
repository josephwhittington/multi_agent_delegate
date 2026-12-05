"""Ollama-specific wire behaviour beyond the shared adapter contract."""

from __future__ import annotations

import json
from typing import Literal

import httpx
import pytest
import respx

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode, ProviderSpec
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.providers import LoadedModel, OllamaProvider
from multi_agent_delegate.providers.ollama import capabilities_from_metadata

from .harness import OLLAMA, make_request

BASE = "http://127.0.0.1:11434"


@pytest.fixture
def provider(client: httpx.AsyncClient, clock: FakeClock) -> OllamaProvider:
    return OllamaProvider(ProviderSpec(id="ollama", kind="ollama", base_url=BASE + "/"), client, clock)


def _show(arch: str = "qwen3", ctx: int = 40960, caps: list[str] | None = None) -> dict[str, object]:
    body: dict[str, object] = {
        "details": {"quantization_level": "Q8_0"},
        "model_info": {"general.architecture": arch, f"{arch}.context_length": ctx},
    }
    if caps is not None:
        body["capabilities"] = caps
    return body


def test_rejects_wrong_kind(client: httpx.AsyncClient) -> None:
    with pytest.raises(DelegateError) as ei:
        OllamaProvider(ProviderSpec(id="x", kind="openai_compat"), client)
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_chat_body_forces_limits_and_schema(provider: OllamaProvider, router: respx.MockRouter) -> None:
    route = router.post(BASE + "/api/chat").respond(200, json=OLLAMA.chat_ok)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    req = make_request(context_tokens=2048, max_output_tokens=300, temperature=0.3, seed=7, stop=("END",))
    await provider.generate(req.model_copy(update={"json_schema": schema}), CancellationToken())
    body = json.loads(route.calls.last.request.content)
    assert body["stream"] is False
    assert body["model"] == "m1"
    assert body["options"] == {"num_ctx": 2048, "num_predict": 300, "temperature": 0.3, "seed": 7, "stop": ["END"]}
    assert body["format"] == schema
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


async def test_chat_body_without_schema_or_seed(provider: OllamaProvider, router: respx.MockRouter) -> None:
    route = router.post(BASE + "/api/chat").respond(200, json=OLLAMA.chat_ok)
    await provider.generate(make_request(seed=None), CancellationToken())
    body = json.loads(route.calls.last.request.content)
    assert "format" not in body
    assert "seed" not in body["options"]
    assert "stop" not in body["options"]


async def test_thinking_off_by_default(provider: OllamaProvider, router: respx.MockRouter) -> None:
    # Live finding: qwen3/qwen3.5 spent the whole num_predict on hidden thinking and returned
    # empty content (done_reason=length). Structured tasks need the answer, not the reasoning.
    route = router.post(BASE + "/api/chat").respond(200, json=OLLAMA.chat_ok)
    await provider.generate(make_request(), CancellationToken())
    assert json.loads(route.calls.last.request.content)["think"] is False


@pytest.mark.parametrize(("think", "expected"), [("off", False), ("on", True), ("model_default", "absent")])
async def test_think_flag_configurable(
    client: httpx.AsyncClient,
    clock: FakeClock,
    router: respx.MockRouter,
    think: Literal["off", "on", "model_default"],
    expected: object,
) -> None:
    spec = ProviderSpec(id="ollama", kind="ollama", base_url=BASE, think=think)
    route = router.post(BASE + "/api/chat").respond(200, json=OLLAMA.chat_ok)
    await OllamaProvider(spec, client, clock).generate(make_request(), CancellationToken())
    body = json.loads(route.calls.last.request.content)
    assert body.get("think", "absent") == expected


async def test_length_finish_and_digest_from_discovery(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/tags").respond(200, json=OLLAMA.list_payload)
    router.post(BASE + "/api/chat").respond(200, json={**OLLAMA.chat_ok, "done_reason": "length"})
    resp = await provider.generate(make_request(), CancellationToken())
    assert resp.model_digest is None  # not discovered yet: unknown, not fabricated
    await provider.list_models()
    resp = await provider.generate(make_request(), CancellationToken())
    assert resp.finish_reason == "length"
    assert resp.model_digest == "abc123"


async def test_incomplete_chat_is_bad_output(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.post(BASE + "/api/chat").respond(200, json={**OLLAMA.chat_ok, "done": False})
    with pytest.raises(DelegateError) as ei:
        await provider.generate(make_request(), CancellationToken())
    assert ei.value.code is ErrorCode.BAD_OUTPUT


async def test_partial_usage_is_provider_sourced_with_none(provider: OllamaProvider, router: respx.MockRouter) -> None:
    # Ollama omits prompt_eval_count when the prompt was served from cache.
    body = {k: v for k, v in OLLAMA.chat_ok.items() if not k.startswith("prompt_eval")}
    router.post(BASE + "/api/chat").respond(200, json=body)
    resp = await provider.generate(make_request(), CancellationToken())
    assert resp.usage.input_tokens is None
    assert resp.usage.output_tokens == 7
    assert resp.usage.token_count_source.value == "provider"
    assert resp.prefill_ms is None


async def test_tags_without_capabilities_falls_back_to_show(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/tags").respond(
        200,
        json={
            "models": [
                {"name": "old", "digest": "d1", "size": 10, "details": {"quantization_level": "Q4_0"}},
                {"name": "broken", "size": 5},
                {"nonsense": True},
            ]
        },
    )

    def show(request: httpx.Request) -> httpx.Response:
        name = json.loads(request.content)["model"]
        if name == "old":
            return httpx.Response(200, json=_show(caps=["completion", "vision"]))
        return httpx.Response(500, json={"error": "boom"})

    show_route = router.post(BASE + "/api/show").mock(side_effect=show)
    models = {m.model_id: m for m in await provider.list_models()}
    assert set(models) == {"old", "broken"}
    old = models["old"]
    assert old.capabilities.max_context_tokens == 40960
    assert old.capabilities.structured_output is True
    assert old.capabilities.vision is True
    assert old.capabilities.tools is False
    assert old.quantization == "Q4_0"
    assert old.digest == "d1"
    assert old.estimated_weights_bytes == 10
    # A model whose metadata cannot be read gets conservative defaults, never name-based guesses.
    assert models["broken"].capabilities.structured_output is False
    assert models["broken"].capabilities.max_context_tokens == 4096
    # Cached: a second listing doesn't re-query show for "old".
    calls = show_route.call_count
    await provider.list_models()
    assert show_route.call_count == calls + 1  # only "broken" retried


async def test_capabilities_from_show_cached(provider: OllamaProvider, router: respx.MockRouter) -> None:
    route = router.post(BASE + "/api/show").respond(200, json=_show(arch="llama", ctx=131072, caps=["completion"]))
    caps = await provider.capabilities("x")
    assert caps.max_context_tokens == 131072
    assert caps.max_output_tokens == 2048
    await provider.capabilities("x")
    assert route.call_count == 1


async def test_show_without_metadata_is_conservative(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.post(BASE + "/api/show").respond(200, json={"model_info": {"weird.context_length": 1024}})
    caps = await provider.capabilities("qwen2.5-coder:7b-instruct")  # name must not matter
    assert caps.structured_output is False
    assert caps.tools is False
    assert caps.max_context_tokens == 1024
    assert caps.max_output_tokens == 1024


async def test_show_non_dict_payload(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.post(BASE + "/api/show").respond(200, json=["x"])
    with pytest.raises(DelegateError) as ei:
        await provider.capabilities("x")
    assert ei.value.code is ErrorCode.BAD_OUTPUT


def test_capabilities_from_metadata_ignores_garbage() -> None:
    caps = capabilities_from_metadata("completion", "big")
    assert caps.structured_output is False
    assert caps.max_context_tokens == 4096


async def test_running_models_reports_vram(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/ps").respond(
        200,
        json={
            "models": [
                {"name": "a", "size": 100, "size_vram": 100, "context_length": 4096, "digest": "x"},
                {"name": "b", "size": 100, "size_vram": 40},
                {"name": "c", "size": 100, "size_vram": 0},
                {"model": "d"},
                "junk",
            ]
        },
    )
    loaded = {m.name: m for m in await provider.running_models()}
    assert loaded["a"].placement == "gpu"
    assert loaded["a"].context_length == 4096
    assert loaded["b"].placement == "split"
    assert loaded["b"].gpu_fraction == pytest.approx(0.4)
    assert loaded["c"].placement == "cpu"
    assert loaded["d"].placement == "unknown"
    assert loaded["d"].gpu_fraction is None


def test_loaded_model_fraction_capped() -> None:
    assert LoadedModel("x", 100, 150).gpu_fraction == 1.0


async def test_running_models_bad_payload(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/ps").respond(200, json={"models": "nope"})
    with pytest.raises(DelegateError) as ei:
        await provider.running_models()
    assert ei.value.code is ErrorCode.BAD_OUTPUT


async def test_health_reports_version_and_loaded(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/version").respond(200, json={"version": "0.40.21"})
    router.get(BASE + "/api/ps").respond(200, json={"models": [{"name": "qwen3:4b", "size": 1, "size_vram": 1}]})
    health = await provider.health()
    assert health.healthy
    assert health.version == "0.40.21"
    assert health.loaded_models == ("qwen3:4b",)


async def test_health_ps_failure_still_healthy(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/version").respond(200, json={"version": "1"})
    router.get(BASE + "/api/ps").respond(500)
    health = await provider.health()
    assert health.healthy
    assert health.loaded_models == ()
    assert "PROVIDER_ERROR" in health.detail


async def test_health_bad_version_payload(provider: OllamaProvider, router: respx.MockRouter) -> None:
    router.get(BASE + "/api/version").respond(200, json={"v": 1})
    health = await provider.health()
    assert not health.healthy


async def test_owned_client_closed(clock: FakeClock) -> None:
    p = OllamaProvider(ProviderSpec(id="o", kind="ollama"), None, clock)
    await p.aclose()
    assert p._client.is_closed
    assert "o" in repr(p)


async def test_shared_client_not_closed(provider: OllamaProvider, client: httpx.AsyncClient) -> None:
    await provider.aclose()
    assert not client.is_closed
