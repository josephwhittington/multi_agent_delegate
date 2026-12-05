"""One behavioural contract, run against every HTTP adapter (spec §10 "same adapter tests for each
backend"). Offline: HTTP is served by a respx router behind an injected client."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
import respx

from multi_agent_delegate.contracts import (
    CancellationToken,
    DelegateError,
    ErrorCode,
    Provider,
    TokenCountSource,
)
from multi_agent_delegate.contracts.fakes import FakeClock

from .harness import HARNESSES, MODEL, SECRET, Harness, make_request


@pytest.fixture(params=HARNESSES, ids=lambda h: h.name)
def h(request: pytest.FixtureRequest) -> Harness:
    harness: Harness = request.param
    return harness


@pytest.fixture
def provider(h: Harness, router: respx.MockRouter, client: httpx.AsyncClient, clock: FakeClock) -> Provider:
    router.get(h.base_url + h.list_path).respond(200, json=h.list_payload)
    h.extra_routes(router)
    return h.build(client, clock)


async def _error(provider: Provider, **req: Any) -> DelegateError:
    with pytest.raises(DelegateError) as ei:
        await provider.generate(make_request(**req), CancellationToken())
    err = ei.value
    assert SECRET not in err.safe_message
    assert SECRET not in str(err)
    return err


# ------------------------------------------------------------ discovery / health


async def test_satisfies_provider_protocol(provider: Provider, h: Harness) -> None:
    assert isinstance(provider, Provider)
    assert provider.provider_id == f"{h.name}-p"
    assert provider.remote is False


async def test_list_models_and_capabilities(provider: Provider) -> None:
    models = list(await provider.list_models())
    assert [m.model_id for m in models] == [MODEL]
    assert models[0].provider_id == provider.provider_id
    caps = await provider.capabilities(MODEL)
    assert caps.structured_output is True
    assert caps.tools is True
    assert caps.max_context_tokens == 8192
    assert models[0].capabilities == caps


async def test_capabilities_unknown_model_unavailable(provider: Provider) -> None:
    await provider.list_models()
    with pytest.raises(DelegateError) as ei:
        await provider.capabilities("nope")
    assert ei.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert ei.value.retryable is False


async def test_health_ok(provider: Provider) -> None:
    health = await provider.health()
    assert health.healthy is True
    assert health.provider_id == provider.provider_id


async def test_health_unreachable_is_unhealthy_not_raise(
    h: Harness, router: respx.MockRouter, client: httpx.AsyncClient, clock: FakeClock
) -> None:
    router.route().mock(side_effect=httpx.ConnectError("refused"))
    health = await h.build(client, clock).health()
    assert health.healthy is False
    assert "connection failed" in health.detail


async def test_list_models_connection_refused(
    h: Harness, router: respx.MockRouter, client: httpx.AsyncClient, clock: FakeClock
) -> None:
    router.route().mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(DelegateError) as ei:
        await h.build(client, clock).list_models()
    assert ei.value.code is ErrorCode.PROVIDER_ERROR
    assert ei.value.retryable is True


async def test_list_models_malformed_payload(
    h: Harness, router: respx.MockRouter, client: httpx.AsyncClient, clock: FakeClock
) -> None:
    router.get(h.base_url + h.list_path).respond(200, json={"unexpected": True})
    with pytest.raises(DelegateError) as ei:
        await h.build(client, clock).list_models()
    assert ei.value.code is ErrorCode.BAD_OUTPUT


# ------------------------------------------------------------ generate: happy path and usage


async def test_generate_maps_usage_and_timings(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    route = h.chat_route(router).respond(200, json=h.chat_ok)
    resp = await provider.generate(make_request(), CancellationToken())
    assert resp.text == "hi"
    assert resp.model_id == MODEL
    assert resp.finish_reason == "stop"
    assert resp.usage.input_tokens == 11
    assert resp.usage.output_tokens == 7
    assert resp.usage.token_count_source is TokenCountSource.PROVIDER
    assert resp.prefill_ms == pytest.approx(2.0)
    assert resp.generation_ms == pytest.approx(5.0)
    assert route.call_count == 1


async def test_generate_null_usage_stays_null(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    h.chat_route(router).respond(200, json=h.chat_no_usage)
    resp = await provider.generate(make_request(), CancellationToken())
    assert resp.usage.input_tokens is None
    assert resp.usage.output_tokens is None
    assert resp.usage.token_count_source is TokenCountSource.UNAVAILABLE
    assert resp.prefill_ms is None
    assert resp.generation_ms is None


# ------------------------------------------------------------ generate: error mapping


@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (429, ErrorCode.OVERLOADED, True),
        (503, ErrorCode.OVERLOADED, True),
        (500, ErrorCode.PROVIDER_ERROR, True),
        (400, ErrorCode.PROVIDER_ERROR, False),
        (401, ErrorCode.PROVIDER_ERROR, False),
        (422, ErrorCode.PROVIDER_ERROR, False),
        (504, ErrorCode.TIMEOUT, True),
    ],
)
async def test_generate_http_status_mapping(
    provider: Provider, h: Harness, router: respx.MockRouter, status: int, code: ErrorCode, retryable: bool
) -> None:
    h.chat_route(router).respond(status, json={"error": f"something odd happened with {SECRET}"})
    err = await _error(provider)
    assert err.code is code
    assert err.retryable is retryable
    assert str(status) in err.safe_message


async def test_generate_model_not_found(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    status, body = h.missing
    h.chat_route(router).respond(status, json=body)
    err = await _error(provider, model_id="nope")
    assert err.code is ErrorCode.MODEL_UNAVAILABLE
    assert err.retryable is False


async def test_generate_context_overflow_from_server(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    status, body = h.overflow
    h.chat_route(router).respond(status, json=body)
    err = await _error(provider)
    assert err.code is ErrorCode.CONTEXT_OVERFLOW
    assert err.retryable is False


@pytest.mark.parametrize(
    "req",
    [
        {"context_tokens": 512, "max_output_tokens": 512},
        {"context_tokens": 512, "max_output_tokens": 100, "messages_chars": 8 * 600},
    ],
    ids=["output-exceeds-window", "prompt-exceeds-window"],
)
async def test_generate_context_overflow_preflight_sends_nothing(
    provider: Provider, h: Harness, router: respx.MockRouter, req: dict[str, Any]
) -> None:
    from multi_agent_delegate.contracts import ChatMessage

    route = h.chat_route(router).respond(200, json=h.chat_ok)
    kw: dict[str, Any] = {k: v for k, v in req.items() if k != "messages_chars"}
    if "messages_chars" in req:
        kw["messages"] = (ChatMessage(role="user", content=SECRET + "x" * req["messages_chars"]),)
    err = await _error(provider, **kw)
    assert err.code is ErrorCode.CONTEXT_OVERFLOW
    assert route.call_count == 0


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (httpx.ReadTimeout("slow"), ErrorCode.TIMEOUT),
        (httpx.ConnectTimeout("slow"), ErrorCode.TIMEOUT),
        (httpx.ConnectError("refused"), ErrorCode.PROVIDER_ERROR),
        (httpx.RemoteProtocolError("reset"), ErrorCode.PROVIDER_ERROR),
    ],
)
async def test_generate_transport_errors(
    provider: Provider, h: Harness, router: respx.MockRouter, exc: Exception, code: ErrorCode
) -> None:
    h.chat_route(router).mock(side_effect=exc)
    err = await _error(provider)
    assert err.code is code
    assert err.retryable is True


@pytest.mark.parametrize(
    "content",
    [b'{"message": {"content": "hi', b"<html>gateway</html>", b"", b"[1, 2]", b'{"done": true}'],
    ids=["partial-json", "html", "empty", "wrong-type", "missing-fields"],
)
async def test_generate_malformed_body(
    provider: Provider, h: Harness, router: respx.MockRouter, content: bytes
) -> None:
    h.chat_route(router).respond(200, content=content, headers={"content-type": "application/json"})
    err = await _error(provider)
    assert err.code is ErrorCode.BAD_OUTPUT


async def test_generate_error_object_in_200_body(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    h.chat_route(router).respond(200, json={"error": "model 'm1' not found"})
    err = await _error(provider)
    assert err.code is ErrorCode.MODEL_UNAVAILABLE


# ------------------------------------------------------------ cancellation


def _hanging(started: asyncio.Event, aborted: asyncio.Event) -> Any:
    async def side_effect(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            aborted.set()
            raise
        raise AssertionError("unreachable")  # pragma: no cover

    return side_effect


async def test_cancel_token_aborts_in_flight_request(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    baseline = asyncio.all_tasks()
    started, aborted = asyncio.Event(), asyncio.Event()
    h.chat_route(router).mock(side_effect=_hanging(started, aborted))
    token = CancellationToken()
    task = asyncio.create_task(provider.generate(make_request(), token))
    async with asyncio.timeout(2):
        await started.wait()
        token.cancel("user cancelled")
        with pytest.raises(DelegateError) as ei:
            await task
    assert ei.value.code is ErrorCode.CANCELLED
    assert ei.value.retryable is False
    assert aborted.is_set(), "in-flight HTTP request was not aborted"
    await asyncio.sleep(0)
    assert asyncio.all_tasks() - baseline == set(), "leaked tasks"


async def test_outer_task_cancellation_aborts_request(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    baseline = asyncio.all_tasks()
    started, aborted = asyncio.Event(), asyncio.Event()
    h.chat_route(router).mock(side_effect=_hanging(started, aborted))
    task = asyncio.create_task(provider.generate(make_request(), CancellationToken()))
    async with asyncio.timeout(2):
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert aborted.is_set()
    await asyncio.sleep(0)
    assert asyncio.all_tasks() - baseline == set()


async def test_precancelled_token_sends_nothing(provider: Provider, h: Harness, router: respx.MockRouter) -> None:
    route = h.chat_route(router).respond(200, json=h.chat_ok)
    token = CancellationToken()
    token.cancel("early")
    with pytest.raises(DelegateError) as ei:
        await provider.generate(make_request(), token)
    assert ei.value.code is ErrorCode.CANCELLED
    assert route.call_count == 0


# ------------------------------------------------------------ remote policy at construction


@pytest.mark.parametrize("url", ["http://192.168.1.5:9000", "http://example.com", "https://10.0.0.1"])
def test_non_loopback_refused_without_remote_flag(
    h: Harness, client: httpx.AsyncClient, clock: FakeClock, url: str
) -> None:
    with pytest.raises(DelegateError) as ei:
        h.build(client, clock, base_url=url)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


def test_non_loopback_allowed_with_remote_flag(h: Harness, client: httpx.AsyncClient, clock: FakeClock) -> None:
    p = h.build(client, clock, base_url="http://192.168.1.5:9000", remote=True)
    assert p.remote is True


@pytest.mark.parametrize("url", ["http://localhost:9000", "http://[::1]:9000", "http://127.0.0.2:9000"])
def test_loopback_variants_accepted(h: Harness, client: httpx.AsyncClient, clock: FakeClock, url: str) -> None:
    assert h.build(client, clock, base_url=url).remote is False


@pytest.mark.parametrize("url", ["ftp://127.0.0.1", "127.0.0.1:11434", "http://"])
def test_invalid_base_url_rejected(h: Harness, client: httpx.AsyncClient, clock: FakeClock, url: str) -> None:
    with pytest.raises(DelegateError) as ei:
        h.build(client, clock, base_url=url)
    assert ei.value.code is ErrorCode.INVALID_INPUT
