"""OpenAI-compatible specifics: structured-output gating, auth header, usage normalisation."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from multi_agent_delegate.contracts import (
    CancellationToken,
    DelegateError,
    ErrorCode,
    ModelCapabilities,
    ModelProfile,
    ProviderSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.providers import OpenAICompatProvider

from .harness import OPENAI, SECRET, make_request

BASE = "http://127.0.0.1:1234"
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def _provider(client: httpx.AsyncClient, clock: FakeClock, structured: bool, **spec: object) -> OpenAICompatProvider:
    profile = ModelProfile(
        provider_id="lms",
        model_id="m1",
        digest="sha256:feed",
        capabilities=ModelCapabilities(structured_output=structured),
    )
    other = ModelProfile(provider_id="someone-else", model_id="m1")
    return OpenAICompatProvider(
        ProviderSpec(id="lms", kind="openai_compat", base_url=BASE, **spec),
        client,
        clock,
        profiles=[profile, other],
    )


def test_rejects_wrong_kind(client: httpx.AsyncClient) -> None:
    with pytest.raises(DelegateError):
        OpenAICompatProvider(ProviderSpec(id="x", kind="ollama"), client)


@pytest.mark.parametrize("structured", [True, False])
async def test_response_format_only_when_configured(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, structured: bool
) -> None:
    route = router.post(BASE + "/v1/chat/completions").respond(200, json=OPENAI.chat_ok)
    p = _provider(client, clock, structured)
    resp = await p.generate(make_request(json_schema=SCHEMA, seed=3, stop=("x",)), CancellationToken())
    body = json.loads(route.calls.last.request.content)
    assert body["max_tokens"] == 256
    assert body["seed"] == 3
    assert body["stop"] == ["x"]
    assert body["stream"] is False
    if structured:
        assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "output", "schema": SCHEMA}}
    else:
        assert "response_format" not in body
    assert resp.model_digest == "sha256:feed"


async def test_unconfigured_model_never_gets_response_format(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter
) -> None:
    route = router.post(BASE + "/v1/chat/completions").respond(200, json=OPENAI.chat_ok)
    p = _provider(client, clock, True)
    resp = await p.generate(make_request(model_id="other", json_schema=SCHEMA, seed=None), CancellationToken())
    body = json.loads(route.calls.last.request.content)
    assert "response_format" not in body
    assert "seed" not in body
    assert resp.model_digest is None


async def test_unconfigured_discovered_model_conservative(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter
) -> None:
    router.get(BASE + "/v1/models").respond(200, json={"data": [{"id": "m1"}, {"id": "qwen2.5-coder:7b"}, {"x": 1}]})
    p = _provider(client, clock, True)
    models = {m.model_id: m for m in await p.list_models()}
    assert set(models) == {"m1", "qwen2.5-coder:7b"}
    assert models["m1"].capabilities.structured_output is True
    unknown = await p.capabilities("qwen2.5-coder:7b")
    assert unknown == ModelCapabilities()
    assert models["qwen2.5-coder:7b"].concurrency_cap == 1


async def test_capabilities_lists_lazily(client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter) -> None:
    route = router.get(BASE + "/v1/models").respond(200, json={"data": [{"id": "z"}]})
    p = _provider(client, clock, False)
    assert (await p.capabilities("z")) == ModelCapabilities()
    assert (await p.capabilities("m1")).structured_output is False  # configured: no HTTP needed
    assert route.call_count == 1


async def test_api_key_header_from_env(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LD_TEST_KEY", "sk-very-secret")
    route = router.get(BASE + "/v1/models").respond(200, json={"data": []})
    p = _provider(client, clock, False, api_key_env="LD_TEST_KEY")
    await p.list_models()
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-very-secret"
    assert "sk-very-secret" not in repr(p)


async def test_api_key_env_missing_sends_no_header(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LD_TEST_KEY", raising=False)
    route = router.get(BASE + "/v1/models").respond(200, json={"data": []})
    await _provider(client, clock, False, api_key_env="LD_TEST_KEY").list_models()
    assert "authorization" not in route.calls.last.request.headers


async def test_usage_normalisation_with_cached_tokens(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter
) -> None:
    payload = {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}},
    }
    router.post(BASE + "/v1/chat/completions").respond(200, json=payload)
    resp = await _provider(client, clock, False).generate(make_request(), CancellationToken())
    assert resp.finish_reason == "length"
    assert (resp.usage.input_tokens, resp.usage.output_tokens, resp.usage.cached_tokens) == (5, 3, 2)
    assert resp.prefill_ms is None


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"prompt_tokens": None}, {"prompt_tokens": -1, "completion_tokens": True}, "garbage"],
)
async def test_unknown_usage_stays_none(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, usage: object
) -> None:
    payload: dict[str, object] = {"choices": [{"message": {"content": "ok"}}]}
    if usage is not None:
        payload["usage"] = usage
    router.post(BASE + "/v1/chat/completions").respond(200, json=payload)
    resp = await _provider(client, clock, False).generate(make_request(), CancellationToken())
    assert resp.usage.input_tokens is None
    assert resp.usage.output_tokens is None
    assert resp.usage.token_count_source.value == "unavailable"


@pytest.mark.parametrize(
    "payload",
    [{"choices": []}, {"choices": [{"message": {"content": None}}]}, {"choices": ["x"]}],
)
async def test_missing_content_bad_output(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, payload: dict[str, object]
) -> None:
    router.post(BASE + "/v1/chat/completions").respond(200, json=payload)
    with pytest.raises(DelegateError) as ei:
        await _provider(client, clock, False).generate(make_request(), CancellationToken())
    assert ei.value.code is ErrorCode.BAD_OUTPUT


@pytest.mark.parametrize(
    "message",
    [
        "This model's maximum context length is 8192 tokens",
        "context_length_exceeded",
        "Trying to keep the first 9000 tokens when context the overflows",
    ],
)
async def test_context_overflow_messages(
    client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter, message: str
) -> None:
    router.post(BASE + "/v1/chat/completions").respond(400, json={"error": {"message": message, "code": None}})
    with pytest.raises(DelegateError) as ei:
        await _provider(client, clock, False).generate(make_request(), CancellationToken())
    assert ei.value.code is ErrorCode.CONTEXT_OVERFLOW
    assert SECRET not in ei.value.safe_message


async def test_health_counts_models(client: httpx.AsyncClient, clock: FakeClock, router: respx.MockRouter) -> None:
    router.get(BASE + "/v1/models").respond(200, json={"data": [{"id": "a"}, {"id": "b"}]})
    health = await _provider(client, clock, False).health()
    assert health.healthy
    assert "2 models" in health.detail
    assert health.version is None
