"""T12: the MCP server as a real subprocess over stdio, with the fake service.

Every test runs from a temporary directory whose name contains spaces (and the config lives
there), to cover Windows paths with spaces end to end.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.types import TextContent

from multi_agent_delegate.mcp_server.server import TOOL_NAMES

pytestmark = pytest.mark.timeout(60)

#: A handshake version the SDK still negotiates with plain initialize.
PROTOCOL_VERSION = "2025-06-18"


@pytest.fixture
def spaced(tmp_path: Path) -> Path:
    d = tmp_path / "dir with spaces" / "it's here"
    d.mkdir(parents=True)
    return d


def _toml_str(p: Path) -> str:
    """TOML basic string (JSON escaping is TOML-compatible); literal '...' cannot hold an apostrophe."""
    return json.dumps(str(p))


@pytest.fixture
def config_file(spaced: Path) -> Path:
    ws = spaced / "my workspace"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "a.py").write_text("print('hi')\n", encoding="utf-8")
    cfg = spaced / "config file.toml"
    cfg.write_text(
        textwrap.dedent(
            f"""\
            default_workspace = "ws"
            [[workspaces]]
            id = "ws"
            root = {_toml_str(ws)}
            [storage]
            path = {_toml_str(spaced / "data" / "db.sqlite")}
            """
        ),
        encoding="utf-8",
    )
    return cfg


def _env(spaced: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MULTI_AGENT_DELEGATE_")}
    env["LOCALAPPDATA"] = str(spaced / "localappdata")
    env["APPDATA"] = str(spaced / "appdata")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _text(result: Any) -> dict[str, Any]:
    block = result.content[0]
    assert isinstance(block, TextContent)
    data: dict[str, Any] = json.loads(block.text)
    return data


async def test_T12_stdio_initialize_list_call(spaced: Path, config_file: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "multi_agent_delegate.mcp_server", "--fake", "--config", str(config_file)],
        env=_env(spaced),
        cwd=str(spaced),
    )
    errlog_path = spaced / "server stderr.log"
    with errlog_path.open("w", encoding="utf-8") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write), ClientSession(read, write) as session:
            init = await session.initialize()
            assert init.server_info.name == "multi-agent-delegate"

            tools = (await session.list_tools()).tools
            assert {t.name for t in tools} == set(TOOL_NAMES)
            for t in tools:
                assert t.input_schema["type"] == "object"
                assert "LOCAL by default" in (t.description or "")

            res = await session.call_tool(
                "delegate_task",
                {"request": {"task_type": "summarize", "prompt": "what", "relative_paths": ["src/a.py"]}},
            )
            assert not res.is_error
            body = _text(res)
            assert body["status"] == "succeeded"
            assert body["output"] == {"kind": "text", "text": "echo:summarize"}

            res = await session.call_tool("summarize_files", {"paths": ["src\\a.py"], "objective": "overview"})
            assert not res.is_error
            assert _text(res)["status"] == "succeeded"

            res = await session.call_tool("list_models", {})
            assert not res.is_error
            assert len(_text(res)["models"]) == 2

            # Error paths: structured, no traceback.
            res = await session.call_tool("summarize_files", {"paths": ["a"], "objective": "o", "workspace_id": "nope"})
            assert res.is_error
            err = _text(res)
            assert err["error"]["code"] == "INVALID_INPUT"
            assert "Traceback" not in json.dumps(err)

            res = await session.call_tool("job_status", {"job_id": "missing"})
            assert res.is_error
            assert _text(res)["error"]["code"] == "INVALID_INPUT"

    log = errlog_path.read_text(encoding="utf-8")
    assert "INFO multi_agent_delegate.mcp_server: config:" in log
    assert str(config_file) in log
    assert "ready on stdio (1 workspace(s))" in log
    assert "tool summarize_files failed: INVALID_INPUT" in log
    assert "stopped" in log


NOISY_SCRIPT = textwrap.dedent(
    """\
    import sys
    from multi_agent_delegate.contracts.fakes import FakeDelegateService
    from multi_agent_delegate.mcp_server.__main__ import run

    async def noisy(config):
        print("NOISE-FROM-STARTUP")  # a misbehaving library printing to stdout
        return FakeDelegateService()

    sys.exit(run(sys.argv[1:], factory=noisy))
    """
)


def _frames(*msgs: dict[str, Any]) -> bytes:
    return b"".join(json.dumps(m).encode() + b"\n" for m in msgs)


def test_T12_stdout_carries_only_jsonrpc_frames(spaced: Path, config_file: Path) -> None:
    script = spaced / "noisy server.py"
    script.write_text(NOISY_SCRIPT, encoding="utf-8")
    stdin = _frames(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "raw-test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "review_code", "arguments": {"paths": ["src/a.py"], "focus": "bugs"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "delegate_task", "arguments": {"request": {"task_type": "bad", "prompt": "p"}}},
        },
    )
    proc = subprocess.Popen(
        [sys.executable, str(script), "--config", str(config_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_env(spaced),
        cwd=str(spaced),
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    killer = threading.Timer(45, proc.kill)
    killer.start()
    try:
        proc.stdin.write(stdin)
        proc.stdin.flush()
        raw_lines: list[bytes] = []
        by_id: dict[int, dict[str, Any]] = {}
        # Keep stdin open (as a real client does) until every response has arrived.
        while set(by_id) != {1, 2, 3, 4}:
            line = proc.stdout.readline()
            assert line, "server closed stdout early"
            raw_lines.append(line)
            msg = json.loads(line)  # every stdout line must be a JSON-RPC frame
            assert msg["jsonrpc"] == "2.0"
            if "id" in msg:
                by_id[msg["id"]] = msg
        # communicate() closes stdin itself (EOF ends the server). Closing it first breaks on
        # POSIX, where communicate() flushes stdin before closing it.
        rest, err_bytes = proc.communicate(timeout=30)
    finally:
        killer.cancel()
    assert proc.returncode == 0, err_bytes.decode(errors="replace")
    for ln in rest.splitlines():
        if ln.strip():
            assert json.loads(ln)["jsonrpc"] == "2.0"
    stdout = b"".join(raw_lines) + rest
    assert b"NOISE" not in stdout
    assert len(by_id[2]["result"]["tools"]) == len(TOOL_NAMES)
    ok = by_id[3]["result"]
    assert not ok.get("isError")
    assert json.loads(ok["content"][0]["text"])["status"] == "succeeded"
    bad = by_id[4]["result"]
    assert bad["isError"] is True
    assert json.loads(bad["content"][0]["text"])["error"]["code"] == "INVALID_INPUT"

    err = err_bytes.decode("utf-8", errors="replace")
    assert "NOISE-FROM-STARTUP" in err
    assert "ready on stdio" in err


def test_T12_fake_env_var_and_config_env(spaced: Path, config_file: Path) -> None:
    env = _env(spaced) | {"MULTI_AGENT_DELEGATE_FAKE_SERVICE": "1", "MULTI_AGENT_DELEGATE_CONFIG": str(config_file)}
    stdin = _frames(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        },
    )
    proc = subprocess.run(
        [sys.executable, "-m", "multi_agent_delegate.mcp_server"],
        input=stdin,
        capture_output=True,
        env=env,
        cwd=str(spaced),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0
    (line,) = [ln for ln in proc.stdout.split(b"\n") if ln.strip()]
    assert json.loads(line)["result"]["serverInfo"]["name"] == "multi-agent-delegate"
    err = proc.stderr.decode(errors="replace")
    assert "FAKE delegate service" in err
    assert "(from env)" in err


def test_T12_config_error_exits_nonzero_with_clean_stdout(spaced: Path) -> None:
    bad = spaced / "bad config.toml"
    bad.write_text('default_workspace = "ghost"\n', encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "multi_agent_delegate.mcp_server", "--fake", "--config", str(bad)],
        input=b"",
        capture_output=True,
        env=_env(spaced),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stdout == b""
    err = proc.stderr.decode(errors="replace")
    assert "configuration error" in err
    assert "default_workspace" in err
