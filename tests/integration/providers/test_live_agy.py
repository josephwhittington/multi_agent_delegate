"""T16 (opt-in, spends a little real AGY quota): one read-only job through the real MCP server over
stdio, the real ``agy`` CLI and a synthetic workspace.

Deselected by default (``-m live``) and skipped unless the owner sets both:

- ``MAD_AGY_EXE``: absolute path to the verified agy executable;
- ``MAD_AGY_OVERAGE_ATTESTED=never``: the owner confirmed AI Credit Overages = Never for the account.

Run (bash), with both variables exported:
``uv run pytest -m live tests/integration/providers/test_live_agy.py -s``
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

pytestmark = [pytest.mark.live, pytest.mark.timeout(600)]

EXE = os.environ.get("MAD_AGY_EXE", "")
ATTESTED = os.environ.get("MAD_AGY_OVERAGE_ATTESTED", "")
MODEL = os.environ.get("MAD_AGY_MODEL", "gemini-4-hydrogen-low")
SECRET = "sk-live-NOT-A-REAL-KEY-0123456789abcdef"


def _usage() -> dict[str, float]:
    out = subprocess.run([EXE, "usage", "--json"], capture_output=True, text=True, timeout=60, check=False)
    data = json.loads(out.stdout.strip().splitlines()[-1])
    return {b["id"]: float(b["remaining_fraction"]) for g in data["command"]["data"]["groups"] for b in g["buckets"]}


def _text(res: Any) -> dict[str, Any]:
    block = res.content[0]
    assert isinstance(block, TextContent)
    data: dict[str, Any] = json.loads(block.text)
    return data


EXE_OK = bool(EXE) and Path(EXE).is_file()


async def test_T16_live_readonly_job_via_mcp(tmp_path: Path) -> None:
    if not EXE_OK:
        pytest.skip("set MAD_AGY_EXE to the verified agy executable")
    if ATTESTED != "never":
        pytest.skip("set MAD_AGY_OVERAGE_ATTESTED=never after confirming AI Credit Overages = Never")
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
id = "agy"
kind = "agy"
remote = true
[providers.agy]
executable = '{EXE}'
allowed_models = ["{MODEL}"]
overage_policy_attested = "never"
overage_attested_on = "live-test"
max_task_seconds = 180
[storage]
path = '{tmp_path / "live.sqlite"}'
[limits]
default_context_tokens = 8192
default_timeout_ms = 240000
""",
        encoding="utf-8",
    )
    before = _usage()
    env = {k: v for k, v in os.environ.items() if not k.startswith("MULTI_AGENT_DELEGATE_")}
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "multi_agent_delegate.mcp_server", "--config", str(cfg)], env=env
    )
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
                    "provider": "agy",
                    "session_id": "live-t16",
                },
            )
            body = _text(res)
            print("review_code:", json.dumps(body)[:2000])
            assert not res.is_error, body
            assert body["provider_id"] == "agy"
            assert body["status"] in ("succeeded", "needs_escalation")
            savings = _text(
                await session.call_tool("get_token_savings", {"session_id": "live-t16", "worker_kind": "agy"})
            )
            print("get_token_savings:", json.dumps(savings["totals"]))
            assert savings["totals"]["runs"] == 1
    after = _usage()
    print("quota before:", before, "after:", after)
    # Only the Gemini pool may move; the Claude/GPT pool must be untouched.
    for k in ("3p-weekly", "3p-5h"):
        assert after.get(k) == before.get(k)
    log = (tmp_path / "server.log").read_text(encoding="utf-8")
    assert SECRET not in log
