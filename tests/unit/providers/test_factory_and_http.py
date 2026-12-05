"""Factory wiring and the shared HTTP helpers."""

from __future__ import annotations

import httpx
import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    DelegateError,
    ErrorCode,
    ModelCapabilities,
    ModelProfile,
    Provider,
    ProviderSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.providers import (
    OllamaProvider,
    OpenAICompatProvider,
    build_providers,
    close_providers,
    is_loopback_url,
)
from multi_agent_delegate.providers._http import as_int, as_ms, classify_http_error, error_text, ns_to_ms


def test_build_providers_for_enabled_specs(clock: FakeClock) -> None:
    lms_profile = ModelProfile(provider_id="lms", model_id="m", capabilities=ModelCapabilities(structured_output=True))
    config = AppConfig(
        providers=(
            ProviderSpec(id="ollama", kind="ollama"),
            ProviderSpec(id="lms", kind="openai_compat", base_url="http://localhost:1234"),
            ProviderSpec(id="off", kind="ollama", enabled=False),
        ),
        models=(lms_profile, ModelProfile(provider_id="ollama", model_id="m")),
    )
    providers = build_providers(config, clock=clock)
    assert [p.provider_id for p in providers] == ["ollama", "lms"]
    assert isinstance(providers[0], OllamaProvider)
    assert isinstance(providers[1], OpenAICompatProvider)
    assert all(isinstance(p, Provider) for p in providers)
    assert providers[1]._profiles == {"m": lms_profile}


async def test_shared_client_and_close(clock: FakeClock) -> None:
    async with httpx.AsyncClient() as client:
        providers = build_providers(AppConfig(), client, clock)
        await close_providers(providers)
        assert not client.is_closed
    owned = build_providers(AppConfig())
    await close_providers(owned)
    assert owned[0]._client.is_closed  # type: ignore[attr-defined]


def test_build_refuses_unflagged_remote() -> None:
    config = AppConfig(providers=(ProviderSpec(id="r", kind="ollama", base_url="http://10.1.2.3:11434"),))
    with pytest.raises(DelegateError) as ei:
        build_providers(config)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:11434", True),
        ("http://localhost", True),
        ("http://api.localhost:8080", True),
        ("http://[::1]:1", True),
        ("https://127.10.0.1", True),
        ("http://0.0.0.0:11434", False),
        ("http://192.168.0.2", False),
        ("http://localhost.example.com", False),
        ("file:///etc/passwd", False),
        ("http://", False),
    ],
)
def test_is_loopback_url(url: str, expected: bool) -> None:
    assert is_loopback_url(url) is expected


def test_error_text_variants() -> None:
    assert error_text(b'{"error": "boom"}') == "boom"
    assert error_text(b'{"message": "m"}') == "m"
    assert error_text(b'{"error": {"message": "x", "type": "t"}}') == "x t"
    assert error_text(b"[1]") == ""
    assert error_text(b"plain text") == "plain text"


def test_classify_extra_statuses() -> None:
    assert classify_http_error("p", 413, b"").code is ErrorCode.CONTEXT_OVERFLOW
    assert classify_http_error("p", 408, b"").code is ErrorCode.TIMEOUT
    assert classify_http_error("p", 400, b'{"error":"server busy, try later"}').code is ErrorCode.OVERLOADED
    err = classify_http_error("p", 502, b"")
    assert err.code is ErrorCode.PROVIDER_ERROR
    assert err.retryable


def test_numeric_coercions_never_fabricate() -> None:
    assert as_int(None) is None
    assert as_int(True) is None
    assert as_int(-3) is None
    assert as_int("5") is None
    assert as_int(5.0) == 5
    assert ns_to_ms(1_500_000) == 1.5
    assert ns_to_ms(None) is None
    assert as_ms(False) is None
    assert as_ms(-1) is None
    assert as_ms(3) == 3.0
