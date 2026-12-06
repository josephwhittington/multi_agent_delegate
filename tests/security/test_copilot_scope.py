"""Security regression tests for remote Copilot provider scope (C4)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from multi_agent_delegate.context.builder import WorkspaceContextBuilder
from multi_agent_delegate.context.paths import normalize_relative_path
from multi_agent_delegate.contracts import (
    AppConfig,
    CopilotSpec,
    DelegateError,
    ErrorCode,
    ModelProfile,
    PatchOutput,
    ProviderSpec,
    TaskRequest,
    TaskType,
    WorkspaceSpec,
)
from multi_agent_delegate.service.routing import RoutingPolicy, remote_authorized, route
from multi_agent_delegate.validation.patch import check_patch, sha256_file


def _copilot_spec(**overrides: object) -> CopilotSpec:
    base: dict[str, object] = {
        "executable": "/usr/local/bin/copilot",
        "worker_profile": "/var/lib/copilot-worker",
        "allowed_models": ("gpt-4.1", "claude-sonnet-4"),
    }
    base.update(overrides)
    return CopilotSpec(**base)  # type: ignore[arg-type]


def _tree_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            out[rel] = "link" if p.is_symlink() else hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# --------------------------------------------------------------------------- config


def test_copilot_provider_requires_copilot_table() -> None:
    with pytest.raises(ValidationError):
        ProviderSpec(id="copilot", kind="copilot", remote=True)


def test_copilot_provider_requires_remote_true() -> None:
    with pytest.raises(ValidationError):
        ProviderSpec(id="copilot", kind="copilot", remote=False, copilot=_copilot_spec())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"executable": "copilot"},
        {"executable": "/usr/local/bin/wrapper.sh"},
        {"allowed_models": ("auto",)},
        {"allowed_models": ("gpt-4.1",), "default_model": "claude-sonnet-4"},
        {"allow_paid_overage": True},
        {"max_ai_credits_per_job": 10},
    ],
)
def test_copilot_spec_rejects_unsafe_settings(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _copilot_spec(**kwargs)


def test_copilot_spec_valid_defaults_overage_unverified() -> None:
    spec = _copilot_spec()
    provider = ProviderSpec(id="copilot", kind="copilot", remote=True, copilot=spec)
    assert provider.copilot is not None
    assert provider.copilot.overage_policy_attested == "unverified"


# --------------------------------------------------------------------------- routing


def _copilot_profile() -> ModelProfile:
    return ModelProfile(
        provider_id="copilot",
        model_id="gpt-4.1",
        rank=1,
        remote=True,
        allowed_tasks=(TaskType.REVIEW_CODE,),
    )


@pytest.mark.parametrize(
    ("cfg_remote", "ws_remote", "req_remote"),
    [
        (True, True, False),
        (False, True, True),
        (True, False, True),
    ],
)
def test_remote_copilot_blocked_unless_all_remote_gates_open(
    cfg_remote: bool, ws_remote: bool, req_remote: bool
) -> None:
    policy = RoutingPolicy(
        allow_remote=cfg_remote,
        enabled_providers=frozenset({"copilot"}),
        remote_providers=frozenset({"copilot"}),
        remote_workspaces=frozenset({"ws"}) if ws_remote else frozenset(),
    )
    req = TaskRequest(
        task_id="t1",
        workspace_id="ws",
        task_type=TaskType.REVIEW_CODE,
        prompt="review",
        allow_remote=req_remote,
    )
    assert not remote_authorized(req, policy)
    with pytest.raises(DelegateError) as ei:
        route(req, [_copilot_profile()], policy)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


# --------------------------------------------------------------------------- context staging


def test_context_excludes_secrets_and_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    (ws_root / ".env").write_text("SECRET=hunter2\n", encoding="utf-8")
    (ws_root / "id_rsa").write_text("PRIVATE\n", encoding="utf-8")
    (ws_root / "app.py").write_text("print('ok')\n", encoding="utf-8")

    cfg = AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(ws_root), allow_remote=True),), allow_remote=True)
    builder = WorkspaceContextBuilder(cfg)

    req = TaskRequest(
        task_id="t1",
        workspace_id="ws",
        task_type=TaskType.REVIEW_CODE,
        prompt="review",
        relative_paths=(".env", "id_rsa", "app.py"),
        allow_remote=True,
    )
    bundle = builder.build_sync(req, 10_000)
    assert "hunter2" not in bundle.content
    assert "PRIVATE" not in bundle.content
    assert set(bundle.file_hashes) == {"app.py"}
    assert {(o.path, o.reason) for o in bundle.omitted_items} == {(".env", "secret"), ("id_rsa", "secret")}

    for bad in ("../outside.txt", "sub/../../outside.txt", "/etc/passwd", "C:\\Windows\\win.ini"):
        with pytest.raises(DelegateError) as ei:
            normalize_relative_path(bad)
        assert ei.value.code is ErrorCode.ACCESS_DENIED


def test_context_rejects_symlink_escape(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws_root.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("OUTSIDE_SECRET\n", encoding="utf-8")
    link = ws_root / "escape.txt"
    try:
        os.symlink(secret, link)
    except OSError:
        pytest.skip("OS refused to create symlink")

    cfg = AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(ws_root), allow_remote=True),), allow_remote=True)
    builder = WorkspaceContextBuilder(cfg)
    req = TaskRequest(
        task_id="t1",
        workspace_id="ws",
        task_type=TaskType.REVIEW_CODE,
        prompt="review",
        relative_paths=("escape.txt",),
        allow_remote=True,
    )
    with pytest.raises(DelegateError) as ei:
        builder.build_sync(req, 10_000)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


# --------------------------------------------------------------------------- patch validation


@pytest.mark.parametrize(
    ("diff", "expected_check"),
    [
        (
            "--- a/docs/readme.md\n+++ b/docs/readme.md\n@@ -1 +1 @@\n-old\n+new\n",
            "patch_forbidden",
        ),
        (
            "--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-API_KEY=old\n+API_KEY=new\n",
            "patch_forbidden",
        ),
        (
            "diff --git a/src/app.py b/src/app.py\nGIT binary patch\nliteral 1\nA\n",
            "patch_binary",
        ),
        (
            "--- a/docs/readme.md\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n",
            "patch_forbidden",
        ),
    ],
)
def test_patch_validation_rejects_unsafe_diffs_and_preserves_workspace(
    tmp_path: Path, diff: str, expected_check: str
) -> None:
    ws_root = tmp_path / "ws"
    (ws_root / "src").mkdir(parents=True)
    (ws_root / "docs").mkdir(parents=True)
    (ws_root / "src/app.py").write_text("x = 1\n", encoding="utf-8")
    (ws_root / "docs/readme.md").write_text("old\n", encoding="utf-8")
    (ws_root / ".env").write_text("API_KEY=old\n", encoding="utf-8")

    spec = WorkspaceSpec(id="ws", root=str(ws_root), extra_deny_patterns=("docs/**",))
    hashes = {rel: sha256_file(ws_root / rel) for rel in ("src/app.py", "docs/readme.md", ".env")}
    before = _tree_hashes(ws_root)

    result = check_patch(PatchOutput(diff=diff, expected_hashes=hashes), spec, ws_root)
    assert not result.passed
    assert _tree_hashes(ws_root) == before
