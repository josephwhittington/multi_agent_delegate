from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anyio
import pytest
from mcp.types import CallToolResult, TextContent

from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, LimitsSpec, WorkspaceSpec
from multi_agent_delegate.contracts.fakes import FakeDelegateService
from multi_agent_delegate.contracts.models import (
    JobSnapshot,
    Priority,
    Status,
    SummaryOutput,
    TaskRequest,
    TaskResult,
    TaskType,
    Timing,
)
from multi_agent_delegate.mcp_server import server as srv
from multi_agent_delegate.mcp_server.server import TOOL_NAMES, RequestBuilder, build_server, parse_since

WS = (WorkspaceSpec(id="ws", root="C:/Program Files/ws"), WorkspaceSpec(id="other", root="C:/other"))


def _config(**kw: Any) -> AppConfig:
    base: dict[str, Any] = {"workspaces": WS, "default_workspace": "ws"}
    base.update(kw)
    return AppConfig(**base)


async def _call(server: Any, name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    res = await server.call_tool(name, args)
    assert isinstance(res, CallToolResult)
    block = res.content[0]
    assert isinstance(block, TextContent)
    return bool(res.is_error), json.loads(block.text)


@pytest.fixture
def fake() -> FakeDelegateService:
    return FakeDelegateService()


async def test_lists_all_tools_with_schemas_and_trust_notes(fake: FakeDelegateService) -> None:
    tools = {t.name: t for t in await build_server(fake, _config()).list_tools()}
    assert set(tools) == set(TOOL_NAMES)
    assert len(tools) == len(TOOL_NAMES) == 17
    for t in tools.values():
        assert t.input_schema["type"] == "object"
        desc = t.description or ""
        assert "LOCAL by default" in desc
        assert "unverified" in desc
        assert "Claude's context" in desc
    for name in ("propose_patch", "generate_tests"):
        assert "Never writes" in (tools[name].description or "")
    req = tools["delegate_task"].input_schema["properties"]["request"]
    assert "task_id" not in req["required"]
    assert "workspace_id" not in req["required"]
    assert "task_type" in req["required"]
    assert "$ref" not in json.dumps(req)
    assert set(tools["extract_data"].input_schema["required"]) == {"paths", "schema"}


CONVENIENCE: list[tuple[str, dict[str, Any], TaskType, Callable[[TaskRequest], bool]]] = [
    ("summarize_files", {"objective": "obj"}, TaskType.SUMMARIZE, lambda r: r.prompt == "obj"),
    ("review_code", {"focus": "security"}, TaskType.REVIEW_CODE, lambda r: r.prompt == "security"),
    ("generate_tests", {"requirements": "edge cases"}, TaskType.GENERATE_TESTS, lambda r: r.prompt == "edge cases"),
    ("propose_patch", {"instruction": "fix bug"}, TaskType.PROPOSE_PATCH, lambda r: r.prompt == "fix bug"),
    ("analyze_logs", {"objective": "why fail"}, TaskType.ANALYZE_LOGS, lambda r: r.prompt == "why fail"),
    (
        "extract_data",
        {"schema": {"type": "object", "properties": {"a": {"type": "string"}}}},
        TaskType.EXTRACT,
        lambda r: r.output_schema == {"type": "object", "properties": {"a": {"type": "string"}}},
    ),
]


@pytest.mark.parametrize(("tool", "extra", "task_type", "check"), CONVENIENCE, ids=[c[0] for c in CONVENIENCE])
async def test_convenience_tools_build_requests(
    fake: FakeDelegateService,
    tool: str,
    extra: dict[str, Any],
    task_type: TaskType,
    check: Callable[[TaskRequest], bool],
) -> None:
    limits = LimitsSpec(default_timeout_ms=5000, default_context_tokens=2048, default_max_output_tokens=256)
    server = build_server(fake, _config(limits=limits))
    is_err, body = await _call(server, tool, {"paths": ["src/a.py", "docs\\b.md"], **extra})
    assert not is_err, body
    assert body["status"] == "succeeded"
    (req,) = fake.requests
    assert req.task_type is task_type
    assert check(req)
    assert req.workspace_id == "ws"
    assert req.relative_paths == ("src/a.py", "docs\\b.md")
    assert len(req.task_id) == 32
    int(req.task_id, 16)  # uuid4 hex
    assert req.allow_patch is False
    assert req.allow_remote is False
    assert (req.timeout_ms, req.context_tokens, req.max_output_tokens) == (5000, 2048, 256)


async def test_convenience_task_ids_are_fresh(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    for _ in range(3):
        await _call(server, "summarize_files", {"paths": ["a"], "objective": "o"})
    assert len({r.task_id for r in fake.requests}) == 3


async def test_explicit_workspace_overrides_default(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, _ = await _call(server, "review_code", {"paths": ["a"], "focus": "f", "workspace_id": "other"})
    assert not is_err
    assert fake.requests[0].workspace_id == "other"


async def test_missing_workspace_without_default_is_invalid_input(fake: FakeDelegateService) -> None:
    server = build_server(fake, AppConfig(workspaces=WS))
    is_err, body = await _call(server, "summarize_files", {"paths": ["a"], "objective": "o"})
    assert is_err
    assert body["status"] == "failed"
    assert body["error"]["code"] == "INVALID_INPUT"
    assert "default_workspace" in body["error"]["safe_message"]
    assert fake.requests == []


async def test_unknown_workspace_is_invalid_input(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "analyze_logs", {"paths": ["a"], "objective": "o", "workspace_id": "nope"})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"
    assert "nope" in body["error"]["safe_message"]


async def test_traversal_path_rejected_before_service(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "summarize_files", {"paths": ["../etc/passwd"], "objective": "o"})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"
    assert fake.requests == []


async def test_delegate_task_fills_defaults(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(
        server, "delegate_task", {"request": {"task_type": "classify", "prompt": "p", "priority": "high"}}
    )
    assert not is_err, body
    req = fake.requests[0]
    assert req.workspace_id == "ws"
    assert len(req.task_id) == 32
    assert req.priority is Priority.HIGH
    assert body["task_id"] == req.task_id


async def test_delegate_task_keeps_given_ids(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    req = {"task_id": "mine", "workspace_id": "other", "task_type": "custom", "prompt": "p", "timeout_ms": 1000}
    is_err, body = await _call(server, "delegate_task", {"request": req})
    assert not is_err
    assert body["task_id"] == "mine"
    assert fake.requests[0].workspace_id == "other"
    assert fake.requests[0].timeout_ms == 1000


@pytest.mark.parametrize("flag", ["allow_remote", "allow_patch"])
async def test_delegate_task_permissions_denied_by_config(fake: FakeDelegateService, flag: str) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "delegate_task", {"request": {"task_type": "custom", "prompt": "p", flag: True}})
    assert is_err
    assert body["error"]["code"] == "ACCESS_DENIED"
    assert fake.requests == []


async def test_delegate_task_permissions_allowed_when_configured(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config(allow_remote=True, allow_patch_apply=True))
    req = {"task_type": "custom", "prompt": "p", "allow_remote": True, "allow_patch": True}
    is_err, _ = await _call(server, "delegate_task", {"request": req})
    assert not is_err


async def test_delegate_task_invalid_type(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "delegate_task", {"request": {"task_type": "nope", "prompt": "p"}})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"
    assert "task_type" in body["error"]["safe_message"]


async def test_delegate_batch_preserves_order(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    tasks = [
        {"task_id": "a", "task_type": "summarize", "prompt": "1"},
        {"task_id": "b", "task_type": "classify", "prompt": "2", "dependency_ids": ["a"]},
        {"task_type": "custom", "prompt": "3"},
    ]
    is_err, body = await _call(server, "delegate_batch", {"tasks": tasks, "fail_fast": True})
    assert not is_err, body
    assert [r["task_id"] for r in body["results"]][:2] == ["a", "b"]
    assert body["batch_id"].startswith("batch-")
    assert body["metrics"]["total"] == 3
    assert [r.task_id for r in fake.requests][:2] == ["a", "b"]


async def test_delegate_batch_limits(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "delegate_batch", {"tasks": []})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"
    many = [{"task_type": "custom", "prompt": "p"}] * 65
    is_err, body = await _call(server, "delegate_batch", {"tasks": many})
    assert is_err
    assert "at most 64" in body["error"]["safe_message"]


async def test_list_models_and_stats(fake: FakeDelegateService) -> None:
    server = build_server(fake, _config())
    is_err, body = await _call(server, "list_models", {})
    assert not is_err
    assert {m["model_id"] for m in body["models"]} == {"fake-small", "fake-large"}
    is_err, body = await _call(
        server, "get_usage_stats", {"since": "2026-01-01T00:00:00+00:00", "task_type": "summarize"}
    )
    assert not is_err
    assert body["jobs"] == 0
    assert "estimates" in body["note"]
    is_err, _ = await _call(server, "get_usage_stats", {"since": 12.5})
    assert not is_err
    is_err, body = await _call(server, "get_usage_stats", {"since": "yesterday"})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"


def test_parse_since() -> None:
    assert parse_since(None) is None
    assert parse_since("") is None
    assert parse_since(5) == 5.0
    assert parse_since("7.5") == 7.5
    assert parse_since("1970-01-01T00:01:00+00:00") == 60.0
    with pytest.raises(DelegateError):
        parse_since("not a time")


class _StatusFake(FakeDelegateService):
    def status(self, job_id: str) -> JobSnapshot | None:
        if job_id != "j1":
            return None
        return JobSnapshot(job_id="j1", task_id="t1", status=Status.RUNNING, priority=Priority.NORMAL, enqueued_at=1.0)

    async def cancel(self, job_id: str) -> bool:
        self.cancelled.append(job_id)
        return job_id == "j1"


async def test_job_status_and_cancel() -> None:
    fake = _StatusFake()
    server = build_server(fake, _config())
    is_err, body = await _call(server, "job_status", {"job_id": "j1"})
    assert not is_err
    assert body["status"] == "running"
    is_err, body = await _call(server, "job_status", {"job_id": "zzz"})
    assert is_err
    assert body["error"]["code"] == "INVALID_INPUT"
    assert (await _call(server, "cancel_job", {"job_id": "j1"}))[1] == {"job_id": "j1", "cancelled": True}
    assert (await _call(server, "cancel_job", {"job_id": "x"}))[1] == {"job_id": "x", "cancelled": False}
    assert fake.cancelled == ["j1", "x"]


async def test_service_delegate_error_is_structured() -> None:
    def boom(req: TaskRequest) -> TaskResult:
        raise DelegateError(ErrorCode.OVERLOADED, "busy")

    server = build_server(FakeDelegateService(responder=boom), _config())
    is_err, body = await _call(server, "summarize_files", {"paths": ["a"], "objective": "o"})
    assert is_err
    assert body == {"status": "failed", "error": {"code": "OVERLOADED", "retryable": True, "safe_message": "busy"}}


async def test_unexpected_exception_hides_details() -> None:
    def boom(req: TaskRequest) -> TaskResult:
        raise RuntimeError("C:\\Users\\secret\\stack")

    server = build_server(FakeDelegateService(responder=boom), _config())
    is_err, body = await _call(server, "summarize_files", {"paths": ["a"], "objective": "o"})
    assert is_err
    assert body["error"]["code"] == "PROVIDER_ERROR"
    assert "secret" not in json.dumps(body)


class _SlowFake(FakeDelegateService):
    async def execute(self, request: TaskRequest) -> TaskResult:
        await anyio.sleep(10)
        raise AssertionError("unreachable")  # pragma: no cover


async def test_transport_deadline_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(srv, "DEADLINE_GRACE_S", 0.0)
    server = build_server(_SlowFake(), _config())
    req = {"task_type": "custom", "prompt": "p", "timeout_ms": 100}
    is_err, body = await _call(server, "delegate_task", {"request": req})
    assert is_err
    assert body["error"]["code"] == "TIMEOUT"


async def test_large_output_bounded_by_config(fake: FakeDelegateService) -> None:
    def big(req: TaskRequest) -> TaskResult:
        return TaskResult(
            task_id=req.task_id,
            job_id="j",
            status=Status.SUCCEEDED,
            output=SummaryOutput(summary="z" * 50_000),
            timing=Timing(queue_ms=0, total_ms=1),
        )

    server = build_server(FakeDelegateService(responder=big), _config(limits=LimitsSpec(max_return_tokens=300)))
    res = await server.call_tool("summarize_files", {"paths": ["a"], "objective": "o"})
    text = res.content[0].text
    assert len(text) <= 900
    assert any("shortened" in w for w in json.loads(text)["warnings"])


def test_request_builder_convenience_direct() -> None:
    b = RequestBuilder(_config())
    r = b.convenience(TaskType.SUMMARIZE, ["a"], "p", None)
    assert r.workspace_id == "ws"
    assert srv.task_request_input_schema()["required"] == ["task_type", "prompt"]
