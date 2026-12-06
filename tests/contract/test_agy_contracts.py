"""Additive AGY contracts: config validation, request fields, usage subsets, error codes."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from multi_agent_delegate.contracts import (
    DEFAULT_RETRYABLE,
    AgySpec,
    AppConfig,
    ErrorCode,
    ProviderSpec,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.config_loader import parse_config_text
from multi_agent_delegate.contracts.models import QuotaObservation, TaskRequest, TaskResult, Timing, Usage

EXE = r"C:\Users\worker\AppData\Local\agy\bin\agy.exe"


def _agy(**kw: object) -> AgySpec:
    base: dict[str, object] = {"executable": EXE, "allowed_models": ("gemini-4-hydrogen-low",)}
    base.update(kw)
    return AgySpec.model_validate(base)


def test_agy_spec_defaults_are_safe() -> None:
    spec = _agy()
    assert spec.allow_paid_overage is False
    assert spec.overage_policy_attested == "unverified"
    assert spec.enable_continuation is False
    assert spec.max_concurrency == 1


@pytest.mark.parametrize(
    "exe",
    [
        "agy.exe",  # relative
        r"C:\Program Files\nodejs\gemini.ps1",
        r"C:\tools\agy.cmd",
        r"C:\tools\agy-wrapper.exe",
        "/usr/local/bin/gemini",
    ],
)
def test_agy_executable_must_be_absolute_agy_binary(exe: str) -> None:
    with pytest.raises(ValidationError):
        _agy(executable=exe)


def test_agy_posix_path_accepted() -> None:
    assert _agy(executable="/home/u/.local/bin/agy").executable.endswith("agy")


@pytest.mark.parametrize("model", ["claude-opus-5-5-high", "claude-sonnet-5-5-low", "gpt-x", ""])
def test_agy_rejects_non_gemini_models(model: str) -> None:
    with pytest.raises(ValidationError):
        _agy(allowed_models=(model,))


def test_agy_paid_overage_cannot_be_enabled() -> None:
    with pytest.raises(ValidationError):
        _agy(allow_paid_overage=True)
    with pytest.raises(ValidationError):
        _agy(enable_continuation=True)


def test_provider_kind_agy_requires_table_and_remote() -> None:
    with pytest.raises(ValidationError):
        ProviderSpec(id="agy", kind="agy", remote=True)
    with pytest.raises(ValidationError):
        ProviderSpec(id="agy", kind="agy", remote=False, agy=_agy())
    with pytest.raises(ValidationError):
        ProviderSpec(id="o", kind="ollama", agy=_agy())
    assert ProviderSpec(id="agy", kind="agy", remote=True, agy=_agy()).agy is not None


def test_toml_round_trip_with_agy_subtable() -> None:
    cfg = parse_config_text(
        f"""
allow_remote = true
[[workspaces]]
id = "repo"
root = 'C:\\repo'
allow_remote = true

[[providers]]
id = "agy"
kind = "agy"
remote = true
enabled = false
[providers.agy]
executable = '{EXE}'
allowed_models = ["gemini-4-hydrogen-low", "gemini-4-neon-high"]
overage_policy_attested = "never"
overage_attested_on = "2026-12-05"
"""
    )
    (p,) = cfg.providers
    assert p.kind == "agy"
    assert p.agy is not None
    assert p.agy.overage_policy_attested == "never"
    assert cfg.workspaces[0].allow_remote is True


def test_workspace_remote_defaults_off_and_timezone_checked() -> None:
    assert WorkspaceSpec(id="w", root="/x").allow_remote is False
    assert AppConfig().timezone == "America/New_York"
    with pytest.raises(ValidationError):
        AppConfig(timezone="Mars/Olympus")


def test_new_error_codes_not_retryable_except_rate_limit() -> None:
    new = [
        ErrorCode.CLI_NOT_INSTALLED,
        ErrorCode.UNSUPPORTED_VERSION,
        ErrorCode.UNSUPPORTED_AUTH_MODE,
        ErrorCode.AUTH_REQUIRED,
        ErrorCode.QUOTA_EXHAUSTED,
        ErrorCode.BILLING_POLICY_UNVERIFIED,
        ErrorCode.UNSAFE_CONFIGURATION,
        ErrorCode.APPROVAL_REQUIRED,
        ErrorCode.PARTIAL_RESULT,
        ErrorCode.PROCESS_FAILED,
        ErrorCode.WORKSPACE_CONFLICT,
    ]
    assert all(DEFAULT_RETRYABLE[c] is False for c in new)
    assert DEFAULT_RETRYABLE[ErrorCode.RATE_LIMITED] is True
    assert set(DEFAULT_RETRYABLE) == set(ErrorCode)


def test_request_new_fields_optional_and_validated() -> None:
    r = TaskRequest(task_id="t", task_type="summarize", prompt="p", workspace_id="w")
    assert r.orchestrator_session_id is None
    assert r.allowed_providers is None
    r2 = TaskRequest(
        task_id="t",
        task_type="summarize",
        prompt="p",
        workspace_id="w",
        orchestrator_session_id="sess-1",
        idempotency_key="k1",
        preferred_provider="agy",
        allowed_providers=("agy",),
        claude_overhead_tokens=1200,
    )
    assert r2.allowed_providers == ("agy",)
    with pytest.raises(ValidationError):
        TaskRequest(task_id="t", task_type="summarize", prompt="p", workspace_id="w", idempotency_key="bad key")
    with pytest.raises(ValidationError):
        TaskRequest(task_id="t", task_type="summarize", prompt="p", workspace_id="w", claude_overhead_tokens=-1)


def test_usage_subsets_default_unknown() -> None:
    u = Usage()
    assert u.thinking_tokens is None
    assert u.total_tokens is None


def test_result_carries_quota_and_artifacts() -> None:
    q = QuotaObservation(provider_id="agy", state="available", observed_at=1.0, source="provider")
    res = TaskResult(
        task_id="t",
        status="needs_escalation",
        escalation_reason="x",
        timing=Timing(queue_ms=0, total_ms=0),
        quota=q,
        artifact_refs=("a1",),
    )
    assert res.quota is not None
    assert res.artifact_refs == ("a1",)


def test_shipped_agy_example_config_is_valid() -> None:
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "config" / "agy.example.toml").read_text(encoding="utf-8")
    cfg = parse_config_text(text)
    agy = next(p for p in cfg.providers if p.kind == "agy")
    assert agy.agy is not None
    assert agy.agy.allow_paid_overage is False
    assert [w.id for w in cfg.workspaces if w.allow_remote] == ["mad"]


def test_shipped_agy_example_config_builds_registry(tmp_path: object) -> None:
    """The example nests 'mad' inside 'projects'; the registry must accept that shape."""
    from pathlib import Path

    from multi_agent_delegate.context import WorkspaceRegistry
    from multi_agent_delegate.contracts import WorkspaceSpec

    assert isinstance(tmp_path, Path)
    text = (Path(__file__).resolve().parents[2] / "config" / "agy.example.toml").read_text(encoding="utf-8")
    cfg = parse_config_text(text)
    outer = next(w for w in cfg.workspaces if w.id == "projects")
    inner = next(w for w in cfg.workspaces if w.id == "mad")
    (tmp_path / "repo").mkdir()
    specs = [
        WorkspaceSpec(id=outer.id, root=str(tmp_path), allow_remote=outer.allow_remote),
        WorkspaceSpec(id=inner.id, root=str(tmp_path / "repo"), allow_remote=inner.allow_remote),
    ]
    assert WorkspaceRegistry(specs).ids == ("mad", "projects")
