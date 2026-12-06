"""Unit tests for CopilotProvider against the offline fake CLI."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import (
    CancellationToken,
    ChatMessage,
    CopilotSpec,
    DelegateError,
    ErrorCode,
    InferenceRequest,
    ProviderSpec,
    TokenCountSource,
)
from multi_agent_delegate.contracts.models import QuotaObservation
from multi_agent_delegate.providers.copilot import CopilotProvider
from tests.security.validation.conftest import pid_alive

FAKE = Path(__file__).resolve().parents[2] / "fixtures" / "copilot" / "fake_copilot.py"
SECRET = "TOP-SECRET-TOKEN-VALUE-9x2z"


def make_spec(tmp_path: Path, **copilot: object) -> ProviderSpec:
    profile = tmp_path / "copilot_profile"
    profile.mkdir(exist_ok=True)
    cfg: dict[str, object] = {
        "executable": r"C:\fake\copilot.exe",
        "worker_profile": str(profile),
        "allowed_models": ("gpt-4.1", "claude-sonnet-4"),
        "default_model": "gpt-4.1",
        "overage_policy_attested": "never",
        "max_task_seconds": 30.0,
    }
    cfg.update(copilot)
    return ProviderSpec(id="copilot", kind="copilot", remote=True, copilot=CopilotSpec.model_validate(cfg))


class MemLeaser:
    def __init__(self) -> None:
        self.leases: dict[str, str] = {}
        self.quota: QuotaObservation | None = None
        self.n = 0
        self.released: list[str] = []

    async def acquire_slot(self, pool: str, capacity: int, ttl_s: float) -> str | None:
        if sum(1 for p in self.leases.values() if p == pool) >= capacity:
            return None
        self.n += 1
        lid = f"L{self.n}"
        self.leases[lid] = pool
        return lid

    async def release_slot(self, lease_id: str) -> None:
        if self.leases.pop(lease_id, None) is not None:
            self.released.append(lease_id)

    async def get_quota_state(self, provider_id: str) -> QuotaObservation | None:
        return self.quota

    async def put_quota_state(self, observation: QuotaObservation) -> None:
        self.quota = observation


def make_provider(
    tmp_path: Path,
    mode: str = "success",
    *,
    leaser: MemLeaser | None = None,
    environ: dict[str, str] | None = None,
    missing_exe: bool = False,
    **copilot: object,
) -> tuple[CopilotProvider, Path]:
    record = tmp_path / f"record-{mode}.json"
    exe = str(tmp_path / "missing_copilot.exe") if missing_exe else sys.executable
    prefix = (exe,) if missing_exe else (sys.executable, str(FAKE), "--fake-mode", mode, "--record", str(record))
    env = dict(environ) if environ is not None else None
    p = CopilotProvider(make_spec(tmp_path, **copilot), leaser=leaser, environ=env, _argv_prefix=prefix)
    return p, record


def make_req(model: str = "gpt-4.1", content: str = "Summarise a.py") -> InferenceRequest:
    return InferenceRequest(
        model_id=model,
        messages=(
            ChatMessage(role="system", content="Summarise."),
            ChatMessage(role="user", content=content),
        ),
        context_tokens=4096,
        max_output_tokens=512,
        correlation_id="c1",
    )


def test_invalid_spec_rejected() -> None:
    bad = ProviderSpec(id="ollama", kind="ollama")
    with pytest.raises(DelegateError) as ei:
        CopilotProvider(bad)
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_success_flags_env_and_usage(tmp_path: Path) -> None:
    env = {
        "SYSTEMROOT": r"C:\Windows",
        "TEMP": str(tmp_path),
        "GITHUB_TOKEN": "ghp_secret",
        "GH_TOKEN": "gho_secret",
        "COPILOT_GITHUB_TOKEN": "github_pat_secret",
        "CUSTOM_TOKEN": "tok_secret",
        "LEAK_ME": SECRET,
    }
    p, rec = make_provider(tmp_path, "success", environ=env)
    assert p.provider_id == "copilot"
    assert p.remote is True
    assert "CopilotProvider" in repr(p)
    resp = await p.generate(make_req(), CancellationToken())
    assert json.loads(resp.text)["summary"] == "The answer is 42."
    assert resp.model_id == "gpt-4.1"
    assert resp.usage.ai_credits == pytest.approx(1.5)
    assert resp.usage.input_tokens == 100
    assert resp.usage.output_tokens == 20
    assert resp.usage.token_count_source is TokenCountSource.PROVIDER
    assert p.quota_snapshot() is not None
    assert p.quota_snapshot().state == "available"  # type: ignore[union-attr]

    r = json.loads(rec.read_text(encoding="utf-8"))
    assert r["cwd_entries"] == []
    assert r["copilot_home"] == str(tmp_path / "copilot_profile")
    for forbidden_env in ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN", "CUSTOM_TOKEN", "LEAK_ME"):
        assert forbidden_env not in r["env_keys"]

    argv = r["argv"]
    for flag in (
        "-p",
        "--output-format",
        "--no-auto-update",
        "--no-color",
        "--model",
        "--max-ai-credits",
        "--usage-output-file",
        "--disable-builtin-mcps",
        "--sync-session=off",
        "--available-tools",
        "--deny-tool",
    ):
        assert flag in argv
    for tool in ("shell", "write", "url"):
        assert tool in argv
    for forbidden in (
        "--allow-all",
        "--allow-all-tools",
        "--allow-all-paths",
        "--allow-all-urls",
        "--yolo",
        "--share",
        "--share-gist",
        "--trust-folder",
        "--resume",
        "--continue",
        "--enable-all-github-mcp-tools",
        "--additional-mcp-config",
    ):
        assert forbidden not in argv
    await p.aclose()


async def test_prompt_overflow_raises_context_overflow(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, "success")
    with pytest.raises(DelegateError) as ei:
        await p.generate(make_req(content="x" * 24_001), CancellationToken())
    assert ei.value.code is ErrorCode.CONTEXT_OVERFLOW


async def test_model_fallback_to_default_or_first(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, "success", default_model="claude-sonnet-4")
    resp = await p.generate(make_req(model="unlisted-model"), CancellationToken())
    assert resp.model_id == "claude-sonnet-4"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("auth", ErrorCode.AUTH_REQUIRED),
        ("quota", ErrorCode.QUOTA_EXHAUSTED),
        ("ratelimit", ErrorCode.RATE_LIMITED),
        ("denied", ErrorCode.APPROVAL_REQUIRED),
        ("malformed", ErrorCode.BAD_OUTPUT),
        ("version_old", ErrorCode.UNSUPPORTED_VERSION),
    ],
)
async def test_failure_modes_mapped(tmp_path: Path, mode: str, expected: ErrorCode) -> None:
    p, _ = make_provider(tmp_path, mode)
    with pytest.raises(DelegateError) as ei:
        await p.generate(make_req(), CancellationToken())
    assert ei.value.code is expected


async def test_missing_exe_raises_cli_not_installed(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, missing_exe=True)
    with pytest.raises(DelegateError) as ei:
        await p.generate(make_req(), CancellationToken())
    assert ei.value.code is ErrorCode.CLI_NOT_INSTALLED


async def test_unverified_overage_policy_blocks_dispatch(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, "success", overage_policy_attested="unverified")
    with pytest.raises(DelegateError) as ei:
        await p.generate(make_req(), CancellationToken())
    assert ei.value.code is ErrorCode.BILLING_POLICY_UNVERIFIED
    h = await p.health()
    assert h.healthy is False


async def test_health_list_models_and_capabilities(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, "success")
    h = await p.health()
    assert h.healthy is True
    assert h.version == "GitHub Copilot CLI 1.0.121."
    models = await p.list_models()
    assert [m.model_id for m in models] == ["gpt-4.1", "claude-sonnet-4"]
    assert all(m.remote is True for m in models)
    caps = await p.capabilities("gpt-4.1")
    assert caps.tools is False
    with pytest.raises(DelegateError) as ei:
        await p.capabilities("unknown-model")
    assert ei.value.code is ErrorCode.MODEL_UNAVAILABLE


async def test_cancel_hang_kills_child_promptly(tmp_path: Path) -> None:
    p, rec = make_provider(tmp_path, "hang")
    token = CancellationToken()
    t0 = time.monotonic()
    task = asyncio.create_task(p.generate(make_req(), token))
    while not rec.exists():
        if time.monotonic() - t0 > 5.0:
            pytest.fail("fake_copilot did not start in time")
        await asyncio.sleep(0.02)
    pid = int(json.loads(rec.read_text(encoding="utf-8"))["pid"])
    token.cancel("user cancelled")
    with pytest.raises(DelegateError) as ei:
        await task
    assert ei.value.code is ErrorCode.CANCELLED
    assert time.monotonic() - t0 < 5.0
    assert not pid_alive(pid)


async def test_concurrency_never_exceeds_max_concurrency(tmp_path: Path) -> None:
    p, _ = make_provider(tmp_path, "success", max_concurrency=1)
    in_flight = 0
    max_seen = 0
    orig_run = p._run

    async def tracked_run(*args: object, **kwargs: object) -> object:
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        try:
            await asyncio.sleep(0.02)
            return await orig_run(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            in_flight -= 1

    p._run = tracked_run  # type: ignore[method-assign]
    res = await asyncio.gather(*(p.generate(make_req(), CancellationToken()) for _ in range(3)))
    assert len(res) == 3
    assert max_seen == 1


async def test_slot_leaser_enforced_and_released(tmp_path: Path) -> None:
    leaser = MemLeaser()
    p, _ = make_provider(tmp_path, "success", leaser=leaser, max_concurrency=1)
    await p.generate(make_req(), CancellationToken())
    assert leaser.leases == {}
    assert len(leaser.released) == 1

    leaser.leases["busy"] = "copilot:copilot"
    with pytest.raises(DelegateError) as ei:
        await p.generate(make_req(), CancellationToken())
    assert ei.value.code is ErrorCode.OVERLOADED
