"""T10 (provider side): remote inference needs AppConfig.allow_remote AND TaskRequest.allow_remote AND
ProviderSpec.remote AND an owner-approved workspace (WorkspaceSpec.allow_remote). No automatic fallback."""

from __future__ import annotations

import itertools

import httpx
import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    DelegateError,
    ErrorCode,
    ProviderSpec,
    TaskRequest,
    TaskType,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider
from multi_agent_delegate.providers import OpenAICompatProvider, authorize_remote, is_remote_authorized

REMOTE_URL = "https://inference.example.net"


def _request(allow_remote: bool) -> TaskRequest:
    return TaskRequest(
        task_id="t1", task_type=TaskType.SUMMARIZE, prompt="p", workspace_id="ws", allow_remote=allow_remote
    )


def _config(allow_remote: bool, spec_remote: bool, ws_remote: bool = True) -> AppConfig:
    spec = ProviderSpec(
        id="p",
        kind="openai_compat",
        base_url=REMOTE_URL if spec_remote else "http://127.0.0.1:1234",
        remote=spec_remote,
    )
    ws = WorkspaceSpec(id="ws", root="/ws", allow_remote=ws_remote)
    return AppConfig(providers=(spec,), allow_remote=allow_remote, workspaces=(ws,))


@pytest.mark.parametrize(
    ("config_allow", "request_allow", "spec_remote"), list(itertools.product([False, True], repeat=3))
)
def test_t10_all_flag_combinations(
    clock: FakeClock, config_allow: bool, request_allow: bool, spec_remote: bool
) -> None:
    provider = FakeProvider(clock, provider_id="p", remote=spec_remote)
    config = _config(config_allow, spec_remote)
    request = _request(request_allow)
    # Local providers need no remote authorization; remote ones need all three flags.
    expected = (not spec_remote) or (config_allow and request_allow and spec_remote)
    assert is_remote_authorized(provider, request, config) is expected
    if expected:
        authorize_remote(provider, request, config)
    else:
        with pytest.raises(DelegateError) as ei:
            authorize_remote(provider, request, config)
        assert ei.value.code is ErrorCode.ACCESS_DENIED
        assert ei.value.retryable is False


def test_remote_provider_without_spec_denied(clock: FakeClock) -> None:
    provider = FakeProvider(clock, provider_id="unlisted", remote=True)
    config = AppConfig(allow_remote=True)
    with pytest.raises(DelegateError) as ei:
        authorize_remote(provider, _request(True), config)
    assert ei.value.code is ErrorCode.ACCESS_DENIED
    assert "remote=true" in ei.value.safe_message


def test_provider_claiming_remote_with_local_spec_denied(clock: FakeClock) -> None:
    provider = FakeProvider(clock, provider_id="p", remote=True)
    assert not is_remote_authorized(provider, _request(True), _config(True, spec_remote=False))


async def test_real_adapter_remote_flow(clock: FakeClock) -> None:
    config = _config(True, spec_remote=True)
    async with httpx.AsyncClient() as client:
        provider = OpenAICompatProvider(config.providers[0], client, clock)
        assert provider.remote is True
        authorize_remote(provider, _request(True), config)
        assert not is_remote_authorized(provider, _request(False), config)


def test_t10_workspace_must_be_approved_for_remote(clock: FakeClock) -> None:
    provider = FakeProvider(clock, provider_id="p", remote=True)
    config = _config(True, True, ws_remote=False)
    with pytest.raises(DelegateError) as ei:
        authorize_remote(provider, _request(True), config)
    assert ei.value.code is ErrorCode.ACCESS_DENIED
    assert "workspace allow_remote" in ei.value.safe_message
    # Local providers never need workspace approval.
    assert is_remote_authorized(
        FakeProvider(clock, provider_id="p", remote=False), _request(False), _config(False, False, ws_remote=False)
    )


def test_nested_workspaces_gate_on_request_workspace_id(clock: FakeClock) -> None:
    """A remote-approved workspace nested inside a local-only one: the same files are remote-eligible
    only when requested through the inner workspace's id, never through the outer one's."""
    provider = FakeProvider(clock, provider_id="p", remote=True)
    spec = ProviderSpec(id="p", kind="openai_compat", base_url=REMOTE_URL, remote=True)
    outer = WorkspaceSpec(id="outer", root="/projects", allow_remote=False)
    inner = WorkspaceSpec(id="inner", root="/projects/repo", allow_remote=True)
    config = AppConfig(providers=(spec,), allow_remote=True, workspaces=(outer, inner))

    def req(ws: str) -> TaskRequest:
        return TaskRequest(task_id="t", task_type=TaskType.SUMMARIZE, prompt="p", workspace_id=ws, allow_remote=True)

    assert is_remote_authorized(provider, req("inner"), config)
    with pytest.raises(DelegateError) as ei:
        authorize_remote(provider, req("outer"), config)
    assert ei.value.code is ErrorCode.ACCESS_DENIED
    assert "workspace allow_remote" in str(ei.value)
