from __future__ import annotations

import pytest
from pydantic import ValidationError

from multi_agent_delegate.contracts import (
    AppConfig,
    DelegateError,
    ErrorCode,
    OutputParser,
    ProviderSpec,
    ValidationProfileSpec,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.fakes import FakeOutputParser
from multi_agent_delegate.contracts.models import SummaryOutput, TaskRequest


def test_defaults_are_safe() -> None:
    c = AppConfig()
    assert c.allow_remote is False
    assert c.allow_patch_apply is False
    assert c.storage.store_content is False
    assert c.providers[0].remote is False
    assert c.limits.max_retries <= 1
    assert c.limits.max_repairs <= 1


def test_workspace_defaults_untrusted_and_deny_secrets() -> None:
    w = WorkspaceSpec(id="w", root="C:/x")
    assert w.trusted is False
    assert w.follow_symlinks is False
    assert ".env" in w.secret_patterns


@pytest.mark.parametrize(
    "kw",
    [
        {"workspaces": (WorkspaceSpec(id="a", root="r"), WorkspaceSpec(id="a", root="s"))},
        {"default_workspace": "missing"},
        {"providers": (ProviderSpec(id="p", kind="ollama"), ProviderSpec(id="p", kind="openai_compat"))},
        {"validation_profiles": (ValidationProfileSpec(name="t", argv=("x",)),) * 2},
    ],
)
def test_config_rejects_duplicates(kw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(kw)


def test_retry_bounds_cannot_exceed_spec() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"limits": {"max_retries": 2}})


def test_config_lookup() -> None:
    c = AppConfig(
        workspaces=(WorkspaceSpec(id="a", root="r"),),
        default_workspace="a",
        validation_profiles=(ValidationProfileSpec(name="pytest", argv=("pytest", "-q")),),
    )
    assert c.workspace("a") is not None
    assert c.workspace("b") is None
    assert c.profile("pytest") is not None


def _req() -> TaskRequest:
    return TaskRequest(task_id="t", task_type="summarize", prompt="p", workspace_id="w")  # type: ignore[arg-type]


def test_fake_parser() -> None:
    p = FakeOutputParser()
    assert isinstance(p, OutputParser)
    out = p.parse(_req(), '{"kind":"summary","summary":"s"}')
    assert isinstance(out, SummaryOutput)
    for bad in ("not json", '{"kind":"text","text":"x"}', '{"kind":"summary"}'):
        with pytest.raises(DelegateError) as ei:
            p.parse(_req(), bad)
        assert ei.value.code is ErrorCode.BAD_OUTPUT
        assert ei.value.retryable
    assert "JSON" in p.repair_prompt(_req(), "x", "bad")
