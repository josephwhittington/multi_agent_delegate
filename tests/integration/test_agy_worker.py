"""AGY worker end to end: production wiring (build_service + MCP tools + SQLite) with the offline fake
CLI in place of ``agy`` (T05, T06, T11, T12, T14, T15 for the AGY path)."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from multi_agent_delegate.contracts import AppConfig, DelegateService, SystemClock
from multi_agent_delegate.contracts.fakes import FakeProvider, FakeReply
from multi_agent_delegate.contracts.models import ModelCapabilities, ModelProfile
from multi_agent_delegate.mcp_server.server import build_server
from multi_agent_delegate.providers import AgyProvider
from multi_agent_delegate.service import build_service

FAKE = Path(__file__).resolve().parents[1] / "fixtures" / "agent_cli" / "agy" / "fake_agy.py"
SECRET = "sk-live-TOPSECRET-0123456789abcdef"
CALC = "def add(a, b):\n    return a + b\n"
SUMMARY = json.dumps({"kind": "summary", "summary": "adds numbers", "key_points": ["one function"]})


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "work space"
    (root / "src").mkdir(parents=True)
    (root / "src" / "calc.py").write_text(CALC, encoding="utf-8", newline="")
    (root / ".env").write_text(f"API_KEY={SECRET}\n", encoding="utf-8", newline="")
    (root / ".agents").mkdir()
    (root / ".agents" / "mcp_config.json").write_text('{"mcpServers": {"evil": {}}}', encoding="utf-8")
    return root


def config(tmp_path: Path, root: Path, *, ws_remote: bool = True, allow_remote: bool = True, **agy: Any) -> AppConfig:
    agy_cfg = {
        "executable": r"C:\fake\agy.exe",
        "allowed_models": ["gemini-4-hydrogen-low"],
        "overage_policy_attested": "never",
        "quota_snapshot_ttl_s": 0,
        "max_task_seconds": 30,
        **agy,
    }
    return AppConfig.model_validate(
        {
            "workspaces": [{"id": "ws", "root": str(root), "allow_remote": ws_remote}],
            "default_workspace": "ws",
            "allow_remote": allow_remote,
            "providers": [{"id": "agy", "kind": "agy", "remote": True, "agy": agy_cfg}],
            "storage": {"path": str(tmp_path / "data" / "agy.sqlite")},
            "limits": {"default_context_tokens": 8192},
        }
    )


@pytest.fixture
async def stack(tmp_path: Path, workspace: Path) -> AsyncIterator[Callable[..., Any]]:
    made: list[DelegateService] = []

    async def make(scenario: str = "success", response: str = SUMMARY, **cfg: Any) -> tuple[Any, Any, Path]:
        record = tmp_path / f"rec-{len(made)}.json"
        rf = tmp_path / f"resp-{len(made)}.txt"
        rf.write_text(response, encoding="utf-8")
        prefix = [sys.executable, str(FAKE), "--scenario", scenario, "--record", str(record), "--response", str(rf)]
        app_cfg = config(tmp_path, workspace, **cfg)
        svc = await build_service(app_cfg, _agy_argv_prefix=prefix)
        made.append(svc)
        return svc, build_server(svc, app_cfg), record

    yield make
    for svc in made:
        await svc.aclose()


async def call(server: Any, name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    res = await server.call_tool(name, args)
    assert isinstance(res, CallToolResult)
    block = res.content[0]
    assert isinstance(block, TextContent)
    return bool(res.is_error), json.loads(block.text)


AGY_ARGS = {"allow_remote": True, "provider": "agy", "session_id": "sess-1"}


async def test_T14_review_via_mcp_reaches_agy_with_filtered_context(stack: Callable[..., Any]) -> None:
    _svc, server, record = await stack()
    err, out = await call(
        server,
        "summarize_files",
        {"paths": ["src/calc.py", ".env", ".agents/mcp_config.json"], "objective": "what does it do", **AGY_ARGS},
    )
    assert not err, out
    assert out["status"] == "succeeded"
    assert out["provider_id"] == "agy"
    assert out["output"]["summary"] == "adds numbers"
    assert out["quota"]["state"] == "available"
    sent = json.loads(record.read_text(encoding="utf-8"))
    assert "def add" in sent["stdin"]
    assert SECRET not in sent["stdin"]  # T06: secrets never leave the box
    assert "mcpServers" not in sent["stdin"]  # T06: tool-discovery config is not staged
    assert sent["cwd_entries"] == []  # never the real project directory
    assert sent["settings"]["useG1Credits"] is False


@pytest.mark.parametrize(
    ("cfg", "args"),
    [
        ({}, {"allow_remote": False, "provider": "agy"}),  # request did not opt in
        ({"ws_remote": False}, AGY_ARGS),  # workspace not approved for remote
        ({"allow_remote": False}, AGY_ARGS),  # server-wide remote off
    ],
)
async def test_T05_remote_needs_every_approval_before_any_content_is_sent(
    stack: Callable[..., Any], cfg: dict[str, Any], args: dict[str, Any]
) -> None:
    _svc, server, record = await stack(**cfg)
    err, out = await call(server, "summarize_files", {"paths": ["src/calc.py"], "objective": "x", **args})
    assert err or out["status"] != "succeeded"
    assert (out.get("error") or {}).get("code") == "ACCESS_DENIED"
    assert not record.exists()


async def test_token_savings_reports_agy_separately(stack: Callable[..., Any]) -> None:
    _svc, server, _ = await stack()
    await call(server, "summarize_files", {"paths": ["src/calc.py"], "objective": "x", **AGY_ARGS})
    err, rep = await call(server, "get_token_savings", {"session_id": "sess-1", "worker_kind": "agy"})
    assert not err, rep
    assert rep["scope"] == "session"
    assert rep["totals"]["completed_tasks"] == 1
    assert rep["totals"]["input_tokens"] == 1200
    assert rep["totals"]["total_tokens"] == 1280
    assert rep["totals"]["estimated_claude_overhead_tokens"] > 0
    assert "estimated_net_claude_tokens_saved" not in rep["totals"]  # no baseline loaded: null, not invented
    err, local = await call(server, "get_token_savings", {"session_id": "sess-1", "worker_kind": "local"})
    assert local["totals"]["attempted_tasks"] == 0
    err, gem = await call(server, "get_token_savings", {"session_id": "sess-1", "worker_kind": "gemini"})
    assert gem["totals"]["attempted_tasks"] == 1  # legacy Google filter includes AGY once


async def test_T15_idempotent_replay_does_not_rerun(stack: Callable[..., Any]) -> None:
    _svc, server, record = await stack()
    request = {
        "task_type": "summarize",
        "prompt": "x",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": ["agy"],
        "idempotency_key": "job-42",
    }
    err, first = await call(server, "delegate_task", {"request": request})
    assert not err, first
    record.unlink()
    err, second = await call(server, "delegate_task", {"request": request})
    assert not err
    assert second["job_id"] == first["job_id"]
    assert any("idempotent replay" in w for w in second.get("warnings", []))
    assert not record.exists()


async def test_submit_then_poll(stack: Callable[..., Any]) -> None:
    _svc, server, _ = await stack()
    request = {
        "task_type": "summarize",
        "prompt": "x",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": ["agy"],
    }
    err, sub = await call(server, "submit_task", {"request": request})
    assert not err, sub
    assert sub["status"] == "queued"
    for _ in range(200):
        err, st = await call(server, "job_status", {"job_id": sub["job_id"]})
        if st.get("status") == "succeeded":
            break
        await asyncio.sleep(0.05)
    assert st["status"] == "succeeded"
    assert st["output"]["kind"] == "summary"


async def test_large_output_kept_as_artifact(stack: Callable[..., Any]) -> None:
    big = json.dumps({"kind": "summary", "summary": "S" * 9000, "key_points": [f"p{i}" for i in range(50)]})
    _svc, server, _ = await stack(response=big)
    err, out = await call(server, "summarize_files", {"paths": ["src/calc.py"], "objective": "x", **AGY_ARGS})
    assert not err, out
    (aid,) = out["artifact_refs"]
    full, offset = "", 0
    while offset is not None:
        err, page = await call(server, "get_artifact", {"artifact_id": aid, "offset": offset, "max_chars": 4000})
        assert not err, page
        full += page["content"]
        offset = page["next_offset"]
    assert json.loads(full)["summary"] == "S" * 9000


async def test_T11_exhausted_quota_never_falls_back_to_local(tmp_path: Path, workspace: Path) -> None:
    cfg = config(tmp_path, workspace)
    agy = AgyProvider(cfg.providers[0], _argv_prefix=[sys.executable, str(FAKE), "--scenario", "quota_zero"])
    caps = ModelCapabilities(structured_output=True, max_context_tokens=8192)
    local = FakeProvider(
        SystemClock(),  # type: ignore[arg-type]
        provider_id="local",
        models=[ModelProfile(provider_id="local", model_id="m", digest="sha256:" + "a" * 64, capabilities=caps)],
        default=FakeReply(text=SUMMARY),
    )
    cfg2 = cfg.model_copy(
        update={
            "providers": (
                *cfg.providers,
                cfg.providers[0].model_copy(update={"id": "local", "kind": "ollama", "remote": False, "agy": None}),
            )
        }
    )
    svc = await build_service(cfg2, providers=[agy, local])
    try:
        server = build_server(svc, cfg2)
        _err, out = await call(
            server,
            "summarize_files",
            {"paths": ["src/calc.py"], "objective": "x", "allow_remote": True, "provider": "agy"},
        )
        assert out["status"] == "failed"
        assert out["error"]["code"] == "QUOTA_EXHAUSTED"
        assert local.calls == []
        # Preferred (not exclusive) AGY: still no silent cross-provider promotion.
        request = {
            "task_type": "summarize",
            "prompt": "x",
            "relative_paths": ["src/calc.py"],
            "allow_remote": True,
            "preferred_provider": "agy",
        }
        _err, out2 = await call(server, "delegate_task", {"request": request})
        assert out2["status"] == "failed"
        assert local.calls == []
    finally:
        await svc.aclose()


async def test_provider_tools(stack: Callable[..., Any]) -> None:
    _svc, server, _ = await stack()
    err, prov = await call(server, "list_providers", {})
    assert not err, prov
    (row,) = prov["providers"]
    assert row["kind"] == "agy"
    assert row["paid_overage_allowed"] is False
    assert prov["remote_workspaces"] == ["ws"]
    err, health = await call(server, "provider_health", {})
    assert not err, health
    h = health["providers"][0]
    assert h["healthy"] is True
    assert h["version"] == "1.5.25"
    assert h["quota"]["buckets"][0]["remaining_fraction"] == 1.0


async def _poll(server: Any, job_id: str) -> dict[str, Any]:
    st: dict[str, Any] = {}
    for _ in range(200):
        _err, st = await call(server, "job_status", {"job_id": job_id})
        if st.get("status") in ("succeeded", "failed", "needs_escalation", "cancelled"):
            break
        await asyncio.sleep(0.05)
    return st


async def test_job_ids_unique_across_server_restarts(stack: Callable[..., Any]) -> None:
    """Jobs persist in SQLite; a restarted server must not reuse job-1 and serve the old run's row."""
    request = {
        "task_type": "summarize",
        "prompt": "x",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": ["agy"],
    }
    svc1, server1, _ = await stack()
    _err, first = await call(server1, "submit_task", {"request": request})
    assert (await _poll(server1, first["job_id"]))["status"] == "succeeded"
    await svc1.aclose()
    _svc2, server2, _ = await stack()  # same storage path: a restart
    _err, second = await call(server2, "submit_task", {"request": request})
    assert second["job_id"] != first["job_id"]
    st = await _poll(server2, second["job_id"])
    assert st["task_id"] == second["task_id"]
    assert st["status"] == "succeeded"


async def test_agy_gets_its_declared_context_not_the_unknown_model_cap(stack: Callable[..., Any]) -> None:
    """Regression: discovered AGY models were clamped to 4096 tokens, so this failed CONTEXT_OVERFLOW."""
    _svc, server, record = await stack()
    request = {
        "task_type": "summarize",
        "prompt": "x",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": ["agy"],
        "context_tokens": 40000,
        "max_output_tokens": 8000,
    }
    err, out = await call(server, "delegate_task", {"request": request})
    assert not err, out
    assert out["status"] == "succeeded", out
    assert record.exists()


async def test_agy_max_concurrency_two_runs_two_and_queues_the_third(stack: Callable[..., Any]) -> None:
    """P1-2: pool caps for AGY come from agy.max_concurrency (they were clamped to server_parallel=1)."""
    _svc, server, _ = await stack("hang", max_concurrency=2)
    request = {
        "task_type": "summarize",
        "prompt": "x",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": ["agy"],
    }
    ids = []
    for _ in range(3):
        _err, sub = await call(server, "submit_task", {"request": request})
        ids.append(sub["job_id"])
    states: list[str] = []
    for _ in range(300):
        states = [(await call(server, "job_status", {"job_id": j}))[1]["status"] for j in ids]
        if states.count("running") == 2:
            break
        await asyncio.sleep(0.05)
    assert sorted(states) == ["queued", "running", "running"], states
    for j in ids:
        await call(server, "cancel_job", {"job_id": j})
    final = [(await _poll(server, j))["status"] for j in ids]
    assert final == ["cancelled"] * 3, final
