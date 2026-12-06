"""Copilot worker end to end: production wiring (build_service + MCP tools + SQLite) with the
offline fake CLI in place of ``copilot`` (T13, T15, T16, T18, billing)."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from multi_agent_delegate.contracts import AppConfig, SystemClock
from multi_agent_delegate.contracts.fakes import FakeProvider, FakeReply
from multi_agent_delegate.contracts.models import ModelCapabilities, ModelProfile, SavingsQuery
from multi_agent_delegate.mcp_server.server import build_server
from multi_agent_delegate.providers import AgyProvider, build_providers, close_providers
from multi_agent_delegate.providers.copilot import CopilotProvider
from multi_agent_delegate.service import build_service, resolve_scope

FAKE_COPILOT = Path(__file__).resolve().parents[1] / "fixtures" / "copilot" / "fake_copilot.py"
FAKE_AGY = Path(__file__).resolve().parents[1] / "fixtures" / "agent_cli" / "agy" / "fake_agy.py"
CALC = "def add(a, b):\n    return a + b\n"
SUMMARY = json.dumps({"kind": "summary", "summary": "adds numbers", "key_points": ["one function"]})

pytestmark = pytest.mark.timeout(20)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "work space"
    (root / "src").mkdir(parents=True)
    (root / "src" / "calc.py").write_text(CALC, encoding="utf-8", newline="")
    return root


def _copilot_entry(tmp_path: Path, pid: str = "copilot", **overrides: Any) -> dict[str, Any]:
    cop_cfg = {
        "executable": r"C:\fake\copilot.exe",
        "worker_profile": str(tmp_path / f"{pid}-home"),
        "allowed_models": ["gpt-4.1"],
        "overage_policy_attested": "never",
        "max_task_seconds": 15,
        **overrides,
    }
    return {"id": pid, "kind": "copilot", "remote": True, "copilot": cop_cfg}


def _agy_entry(pid: str = "agy", **overrides: Any) -> dict[str, Any]:
    agy_cfg = {
        "executable": r"C:\fake\agy.exe",
        "allowed_models": ["gemini-4-hydrogen-low"],
        "overage_policy_attested": "never",
        "quota_snapshot_ttl_s": 0,
        "max_task_seconds": 15,
        **overrides,
    }
    return {"id": pid, "kind": "agy", "remote": True, "agy": agy_cfg}


def _config(tmp_path: Path, root: Path, providers: list[dict[str, Any]]) -> AppConfig:
    return AppConfig.model_validate(
        {
            "workspaces": [{"id": "ws", "root": str(root), "allow_remote": True}],
            "default_workspace": "ws",
            "allow_remote": True,
            "providers": providers,
            "storage": {"path": str(tmp_path / "data" / "copilot.sqlite")},
            "limits": {"default_context_tokens": 8192},
        }
    )


async def _call(server: Any, name: str, args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    res = await server.call_tool(name, args)
    assert isinstance(res, CallToolResult)
    block = res.content[0]
    assert isinstance(block, TextContent)
    return bool(res.is_error), json.loads(block.text)


async def _poll(server: Any, job_id: str) -> dict[str, Any]:
    st: dict[str, Any] = {}
    for _ in range(200):
        _err, st = await _call(server, "job_status", {"job_id": job_id})
        if st.get("status") in ("succeeded", "failed", "needs_escalation", "cancelled"):
            break
        await asyncio.sleep(0.05)
    return st


def _task(task_id: str, provider: str, **extra: Any) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "task_type": "summarize",
        "prompt": "summarize calc",
        "relative_paths": ["src/calc.py"],
        "allow_remote": True,
        "allowed_providers": [provider],
        **extra,
    }


async def test_T13_dag_batch_dependency_failure_and_validation(tmp_path: Path, workspace: Path) -> None:
    rec_ok = tmp_path / "rec-ok.json"
    rec_fail = tmp_path / "rec-fail.json"
    cfg = _config(
        tmp_path,
        workspace,
        [_copilot_entry(tmp_path, "copilot-ok"), _copilot_entry(tmp_path, "copilot-fail")],
    )
    p_ok = CopilotProvider(
        cfg.providers[0],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "success", "--record", str(rec_ok)],
    )
    p_fail = CopilotProvider(
        cfg.providers[1],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "quota", "--record", str(rec_fail)],
    )
    svc = await build_service(cfg, providers=[p_ok, p_fail])
    try:
        server = build_server(svc, cfg)
        # Duplicate task_ids and cycles are rejected before any process executes.
        err, dup = await _call(
            server,
            "delegate_batch",
            {"tasks": [_task("dup", "copilot-ok"), _task("dup", "copilot-ok")]},
        )
        assert err
        assert dup["error"]["code"] == "INVALID_INPUT"
        assert not rec_ok.exists()

        err, cyc = await _call(
            server,
            "delegate_batch",
            {
                "tasks": [
                    _task("a", "copilot-ok", dependency_ids=["b"]),
                    _task("b", "copilot-ok", dependency_ids=["a"]),
                ]
            },
        )
        assert err
        assert cyc["error"]["code"] == "INVALID_INPUT"
        assert not rec_ok.exists()

        err, out = await _call(
            server,
            "delegate_batch",
            {
                "tasks": [
                    _task("t1", "copilot-ok"),
                    _task("t2", "copilot-ok"),
                    _task("t-fail", "copilot-fail"),
                    _task("t-dep", "copilot-ok", dependency_ids=["t-fail"]),
                ]
            },
        )
        assert not err, out
        by_id = {r["task_id"]: r for r in out["results"]}
        assert by_id["t1"]["status"] == "succeeded"
        assert by_id["t2"]["status"] == "succeeded"
        assert by_id["t-fail"]["status"] == "failed"
        assert by_id["t-dep"]["status"] == "blocked"
        assert by_id["t-dep"]["error"]["code"] == "DEPENDENCY_FAILED"
    finally:
        await svc.aclose()
        await close_providers([p_ok, p_fail])


async def test_T15_mixed_batch_and_no_cross_provider_fallback(tmp_path: Path, workspace: Path) -> None:
    rf = tmp_path / "agy-resp.txt"
    rf.write_text(SUMMARY, encoding="utf-8")
    cfg = _config(tmp_path, workspace, [_copilot_entry(tmp_path, "copilot"), _agy_entry("agy")])
    p_cop = build_providers(
        cfg.model_copy(update={"providers": (cfg.providers[0],)}),
        _copilot_argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "success"],
    )[0]
    p_agy = AgyProvider(
        cfg.providers[1],
        _argv_prefix=[sys.executable, str(FAKE_AGY), "--scenario", "success", "--response", str(rf)],
    )
    svc = await build_service(cfg, providers=[p_cop, p_agy])
    try:
        server = build_server(svc, cfg)
        err, out = await _call(
            server,
            "delegate_batch",
            {"tasks": [_task("cop-1", "copilot"), _task("agy-1", "agy")]},
        )
        assert not err, out
        by_id = {r["task_id"]: r for r in out["results"]}
        assert by_id["cop-1"]["status"] == "succeeded"
        assert by_id["cop-1"]["provider_id"] == "copilot"
        assert by_id["agy-1"]["status"] == "succeeded"
        assert by_id["agy-1"]["provider_id"] == "agy"
    finally:
        await svc.aclose()
        await close_providers([p_cop, p_agy])

    # When copilot fails with QUOTA_EXHAUSTED, allowed_providers=['copilot'] never falls back.
    rec_agy = tmp_path / "rec-agy-fallback.json"
    cfg2 = _config(
        tmp_path / "fb",
        workspace,
        [
            _copilot_entry(tmp_path / "fb", "copilot"),
            _agy_entry("agy"),
            {"id": "local", "kind": "ollama", "remote": False},
        ],
    )
    p_cop_q = CopilotProvider(
        cfg2.providers[0],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "quota"],
    )
    p_agy_fb = AgyProvider(
        cfg2.providers[1],
        _argv_prefix=[sys.executable, str(FAKE_AGY), "--scenario", "success", "--record", str(rec_agy)],
    )
    caps = ModelCapabilities(structured_output=True, max_context_tokens=8192)
    local = FakeProvider(
        SystemClock(),  # type: ignore[arg-type]
        provider_id="local",
        models=[ModelProfile(provider_id="local", model_id="m", digest="sha256:" + "a" * 64, capabilities=caps)],
        default=FakeReply(text=SUMMARY),
    )
    svc2 = await build_service(cfg2, providers=[p_cop_q, p_agy_fb, local])
    try:
        server2 = build_server(svc2, cfg2)
        _err, res = await _call(server2, "delegate_task", {"request": _task("cop-q", "copilot")})
        assert res["status"] == "failed"
        assert res["error"]["code"] == "QUOTA_EXHAUSTED"
        assert local.calls == []
        assert not rec_agy.exists()
    finally:
        await svc2.aclose()
        await close_providers([p_cop_q, p_agy_fb])


async def test_T16_savings_ledger_separates_copilot_and_agy(tmp_path: Path, workspace: Path) -> None:
    rf = tmp_path / "agy-resp.txt"
    rf.write_text(SUMMARY, encoding="utf-8")
    cfg = _config(tmp_path, workspace, [_copilot_entry(tmp_path, "copilot"), _agy_entry("agy")])
    p_cop = CopilotProvider(
        cfg.providers[0],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "success"],
    )
    p_agy = AgyProvider(
        cfg.providers[1],
        _argv_prefix=[sys.executable, str(FAKE_AGY), "--scenario", "success", "--response", str(rf)],
    )
    svc = await build_service(cfg, providers=[p_cop, p_agy])
    try:
        server = build_server(svc, cfg)
        err, out = await _call(
            server,
            "delegate_batch",
            {"tasks": [_task("cop-1", "copilot"), _task("agy-1", "agy")]},
        )
        assert not err, out
        start, end = resolve_scope("today", now=datetime.now().timestamp(), tz=cfg.timezone)
        cop_rep = await svc.token_savings(  # type: ignore[attr-defined]
            SavingsQuery(start_at=start, end_at=end, worker_kinds=("copilot",), timezone=cfg.timezone),
            scope="today",
            worker_kind_label="copilot",
        )
        agy_rep = await svc.token_savings(  # type: ignore[attr-defined]
            SavingsQuery(start_at=start, end_at=end, worker_kinds=("agy",), timezone=cfg.timezone),
            scope="today",
            worker_kind_label="agy",
        )
        assert cop_rep.totals.completed_tasks == 1
        assert cop_rep.totals.ai_credits == pytest.approx(1.5)
        assert agy_rep.totals.completed_tasks == 1
        assert agy_rep.totals.input_tokens == 1200
    finally:
        await svc.aclose()
        await close_providers([p_cop, p_agy])


async def test_T18_cancel_running_copilot_job_frees_slot(tmp_path: Path, workspace: Path) -> None:
    cfg = _config(tmp_path, workspace, [_copilot_entry(tmp_path, "copilot", max_concurrency=1)])
    p_cop = CopilotProvider(
        cfg.providers[0],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "hang"],
    )
    svc = await build_service(cfg, providers=[p_cop])
    try:
        server = build_server(svc, cfg)
        _err, sub1 = await _call(server, "submit_task", {"request": _task("h1", "copilot")})
        _err, sub2 = await _call(server, "submit_task", {"request": _task("h2", "copilot")})
        j1, j2 = sub1["job_id"], sub2["job_id"]

        for _ in range(200):
            _, s1 = await _call(server, "job_status", {"job_id": j1})
            if s1.get("status") == "running":
                break
            await asyncio.sleep(0.05)
        assert s1["status"] == "running"

        _err, c1 = await _call(server, "cancel_job", {"job_id": j1})
        assert c1["cancelled"] is True
        assert (await _poll(server, j1))["status"] == "cancelled"

        # Slot is freed so the queued second job transitions to running.
        for _ in range(200):
            _, s2 = await _call(server, "job_status", {"job_id": j2})
            if s2.get("status") == "running":
                break
            await asyncio.sleep(0.05)
        assert s2["status"] == "running"
        await _call(server, "cancel_job", {"job_id": j2})
        assert (await _poll(server, j2))["status"] == "cancelled"
    finally:
        await svc.aclose()
        await close_providers([p_cop])


async def test_billing_policy_unverified_blocks_dispatch(tmp_path: Path, workspace: Path) -> None:
    rec = tmp_path / "rec-billing.json"
    cfg = _config(
        tmp_path,
        workspace,
        [_copilot_entry(tmp_path, "copilot", overage_policy_attested="unverified")],
    )
    p_cop = CopilotProvider(
        cfg.providers[0],
        _argv_prefix=[sys.executable, str(FAKE_COPILOT), "--fake-mode", "success", "--record", str(rec)],
    )
    svc = await build_service(cfg, providers=[p_cop])
    try:
        server = build_server(svc, cfg)
        _err, out = await _call(server, "delegate_task", {"request": _task("b1", "copilot")})
        assert out["status"] == "failed"
        assert out["error"]["code"] == "BILLING_POLICY_UNVERIFIED"
        if rec.exists():
            assert "-p" not in json.loads(rec.read_text(encoding="utf-8"))["argv"]
    finally:
        await svc.aclose()
        await close_providers([p_cop])
