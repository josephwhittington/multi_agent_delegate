"""Unit tests for the read-only ``check_patch_set`` MCP tool."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.types import CallToolResult, TextContent

from multi_agent_delegate.contracts import AppConfig, WorkspaceSpec
from multi_agent_delegate.contracts.errors import ErrorCode, ErrorInfo
from multi_agent_delegate.contracts.fakes import FakeDelegateService
from multi_agent_delegate.contracts.models import (
    Evidence,
    PatchOutput,
    Status,
    SummaryOutput,
    TaskResult,
    Timing,
)
from multi_agent_delegate.mcp_server.server import build_server
from multi_agent_delegate.validation.patch import sha256_file


class ResultsService(FakeDelegateService):
    """Stub service returning pre-recorded TaskResult objects by job_id."""

    def __init__(self, results: dict[str, TaskResult]) -> None:
        super().__init__()
        self._results = results

    async def result(self, job_id: str) -> TaskResult | None:
        return self._results.get(job_id)

    def status(self, job_id: str) -> None:
        return None


def _server(tmp_path: Path, results: dict[str, TaskResult]) -> Any:
    cfg = AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(tmp_path)),), default_workspace="ws")
    return build_server(ResultsService(results), cfg)


async def _call(server: Any, name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    res = await server.call_tool(name, args)
    assert isinstance(res, CallToolResult)
    block = res.content[0]
    assert isinstance(block, TextContent)
    return bool(res.is_error), json.loads(block.text)


def _patch_result(task_id: str, job_id: str, path: str, diff: str, base_sha: str) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        job_id=job_id,
        status=Status.SUCCEEDED,
        output=PatchOutput(diff=diff, expected_hashes={}),
        evidence=(Evidence(path=path, start_line=1, end_line=1, content_sha256=base_sha),),
        timing=Timing(queue_ms=0, total_ms=1),
    )


def _make_workspace(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_bytes(b"x = 1\n")
    b.write_bytes(b"y = 2\n")
    return a, b


async def test_disjoint_patches_accepted(tmp_path: Path) -> None:
    a, b = _make_workspace(tmp_path)
    diff_a = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 10\n"
    diff_b = "--- a/b.py\n+++ b/b.py\n@@ -1,1 +1,1 @@\n-y = 2\n+y = 20\n"
    results = {
        "j1": _patch_result("t1", "j1", "a.py", diff_a, sha256_file(a)),
        "j2": _patch_result("t2", "j2", "b.py", diff_b, sha256_file(b)),
    }
    is_err, body = await _call(_server(tmp_path, results), "check_patch_set", {"job_ids": ["j1", "j2"]})
    assert not is_err, body
    assert [r["job_id"] for r in body["accepted"]] == ["j1", "j2"]
    assert body["conflicts"] == []
    assert body["invalid"] == []
    assert body["skipped"] == []
    assert a.read_bytes() == b"x = 1\n"
    assert b.read_bytes() == b"y = 2\n"


async def test_case_insensitive_conflict_rejected(tmp_path: Path) -> None:
    a, b = _make_workspace(tmp_path)
    diff_1 = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 10\n"
    diff_2 = "--- a/A.py\n+++ b/A.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 20\n"
    sha = sha256_file(a)
    results = {
        "j1": _patch_result("t1", "j1", "a.py", diff_1, sha),
        "j2": _patch_result("t2", "j2", "A.py", diff_2, sha),
    }
    is_err, body = await _call(_server(tmp_path, results), "check_patch_set", {"job_ids": ["j1", "j2"]})
    assert not is_err, body
    assert [r["job_id"] for r in body["accepted"]] == ["j1"]
    assert len(body["conflicts"]) == 1
    assert body["conflicts"][0]["job_id"] == "j2"
    assert body["conflicts"][0]["conflicts_with_job_id"] == "j1"
    assert body["conflicts"][0]["paths"] == ["A.py"]
    assert a.read_bytes() == b"x = 1\n"
    assert b.read_bytes() == b"y = 2\n"


async def test_stale_base_hash_in_invalid(tmp_path: Path) -> None:
    a, b = _make_workspace(tmp_path)
    old_sha = sha256_file(a)
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 10\n"
    a.write_bytes(b"x = 999\n")
    results = {"j1": _patch_result("t1", "j1", "a.py", diff, old_sha)}
    is_err, body = await _call(_server(tmp_path, results), "check_patch_set", {"job_ids": ["j1"]})
    assert not is_err, body
    assert body["accepted"] == []
    assert len(body["invalid"]) == 1
    assert any(c["name"] == "patch_base_hashes" for c in body["invalid"][0]["failed_checks"])
    assert a.read_bytes() == b"x = 999\n"
    assert b.read_bytes() == b"y = 2\n"


async def test_unknown_and_failed_jobs_skipped(tmp_path: Path) -> None:
    a, b = _make_workspace(tmp_path)
    failed_res = TaskResult(
        task_id="t_fail",
        job_id="j_fail",
        status=Status.FAILED,
        output=SummaryOutput(summary="nope"),
        error=ErrorInfo(code=ErrorCode.PROVIDER_ERROR, retryable=False, safe_message="boom"),
        timing=Timing(queue_ms=0, total_ms=1),
    )
    results = {"j_fail": failed_res}
    is_err, body = await _call(_server(tmp_path, results), "check_patch_set", {"job_ids": ["j_missing", "j_fail"]})
    assert not is_err, body
    assert body["accepted"] == []
    assert len(body["skipped"]) == 2
    assert "unknown" in body["skipped"][0]["reason"].lower()
    assert body["skipped"][0]["task_id"] is None
    assert "failed" in body["skipped"][1]["reason"].lower()
    assert body["skipped"][1]["task_id"] == "t_fail"
    assert a.read_bytes() == b"x = 1\n"
    assert b.read_bytes() == b"y = 2\n"


async def test_duplicate_job_id_checked_once(tmp_path: Path) -> None:
    a, _ = _make_workspace(tmp_path)
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 10\n"
    results = {"j1": _patch_result("t1", "j1", "a.py", diff, sha256_file(a))}
    is_err, body = await _call(_server(tmp_path, results), "check_patch_set", {"job_ids": ["j1", "j1"]})
    assert not is_err, body
    assert [r["job_id"] for r in body["accepted"]] == ["j1"]
    assert body["conflicts"] == []


async def test_unknown_workspace_is_error(tmp_path: Path) -> None:
    is_err, body = await _call(_server(tmp_path, {}), "check_patch_set", {"job_ids": ["j1"], "workspace_id": "nope"})
    assert is_err, body
