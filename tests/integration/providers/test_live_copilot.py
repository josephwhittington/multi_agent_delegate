"""T19 (opt-in, spends a little real Copilot AI-credit allowance): one read-only job through the real
MCP server over stdio, the real ``copilot`` CLI and a synthetic workspace.

Deselected by default (``-m live``) and skipped unless the owner sets all of:

- ``MAD_COPILOT_EXE``: absolute path to the verified copilot executable;
- ``MAD_COPILOT_HOME``: the dedicated, already signed-in worker profile (COPILOT_HOME);
- ``MAD_COPILOT_OVERAGE_ATTESTED=never``: the owner confirmed additional paid usage is disabled.

Optional ``MAD_COPILOT_MODEL`` (default ``claude-haiku-5.5``).

Run (bash), with the variables exported:
``uv run pytest -m live tests/integration/providers/test_live_copilot.py -s``
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

pytestmark = [pytest.mark.live, pytest.mark.timeout(600)]

EXE = os.environ.get("MAD_COPILOT_EXE", "")
HOME = os.environ.get("MAD_COPILOT_HOME", "")
ATTESTED = os.environ.get("MAD_COPILOT_OVERAGE_ATTESTED", "")
MODEL = os.environ.get("MAD_COPILOT_MODEL", "claude-haiku-5.5")
SECRET = "sk-live-NOT-A-REAL-KEY-0123456789abcdef"
EXE_OK = bool(EXE) and Path(EXE).is_file()
HOME_OK = bool(HOME) and Path(HOME).is_dir()


def _snapshot(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _log(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _text(res: Any) -> dict[str, Any]:
    block = res.content[0]
    assert isinstance(block, TextContent)
    data: dict[str, Any] = json.loads(block.text)
    return data


def _setup(tmp_path: Path) -> tuple[Path, StdioServerParameters]:
    ws = tmp_path / "synthetic ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef divide(a, b):\n    return a / b\n", encoding="utf-8"
    )
    (ws / ".env").write_text(f"API_KEY={SECRET}\n", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
allow_remote = true
default_workspace = "ws"
[[workspaces]]
id = "ws"
root = '{ws}'
allow_remote = true
[[providers]]
id = "copilot"
kind = "copilot"
remote = true
[providers.copilot]
executable = '{EXE}'
worker_profile = '{HOME}'
allowed_models = ["{MODEL}"]
default_model = "{MODEL}"
overage_policy_attested = "never"
overage_attested_on = "live-test"
max_task_seconds = 240
max_ai_credits_per_job = 30
[storage]
path = '{tmp_path / "live.sqlite"}'
[limits]
default_context_tokens = 8192
default_timeout_ms = 300000
""",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MULTI_AGENT_DELEGATE_")}
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "multi_agent_delegate.mcp_server", "--config", str(cfg)], env=env
    )
    return ws, params


async def test_T19_live_readonly_copilot_job_via_mcp(tmp_path: Path) -> None:
    if not EXE_OK:
        pytest.skip("set MAD_COPILOT_EXE to the verified copilot executable")
    if not HOME_OK:
        pytest.skip("set MAD_COPILOT_HOME to the signed-in worker profile directory")
    if ATTESTED != "never":
        pytest.skip("set MAD_COPILOT_OVERAGE_ATTESTED=never after confirming additional paid usage is disabled")
    ws, params = _setup(tmp_path)
    before = _snapshot(ws)
    with (tmp_path / "server.log").open("w", encoding="utf-8") as errlog:
        async with stdio_client(params, errlog=errlog) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            health = _text(await session.call_tool("provider_health", {}))
            print("provider_health:", json.dumps(health)[:600])
            res = await session.call_tool(
                "review_code",
                {
                    "paths": ["src/calc.py", ".env"],
                    "focus": "Find the most important bug. Be brief.",
                    "allow_remote": True,
                    "provider": "copilot",
                    "session_id": "live-t19",
                },
            )
            body = _text(res)
            print("review_code:", json.dumps(body)[:2000])
            assert not res.is_error, body
            assert body["provider_id"] == "copilot"
            assert body["status"] in ("succeeded", "needs_escalation")
            savings = _text(
                await session.call_tool("get_token_savings", {"session_id": "live-t19", "worker_kind": "copilot"})
            )
            print("get_token_savings:", json.dumps(savings["totals"]))
            assert savings["totals"]["runs"] == 1
            assert savings["totals"]["ai_credits"] is not None
    # The worker never writes to the workspace, and the withheld secret never reaches the log.
    assert _snapshot(ws) == before
    log = _log(tmp_path / "server.log")
    assert SECRET not in log
