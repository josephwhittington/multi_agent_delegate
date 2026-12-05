from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from mcp.server.mcpserver import MCPServer

from multi_agent_delegate.contracts import AppConfig, DelegateService
from multi_agent_delegate.contracts.fakes import FakeDelegateService
from multi_agent_delegate.mcp_server import __main__ as entry


@pytest.fixture(autouse=True)
def _restore_logging() -> object:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield None
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def no_stdio(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def fake_run(self: MCPServer[object]) -> None:
        print("printed while serving goes wherever stdout points", file=sys.stderr)
        calls.append(self.name)

    monkeypatch.setattr(MCPServer, "run_stdio_async", fake_run)
    return calls


def test_configure_logging_targets_stderr() -> None:
    root = logging.getLogger()
    root.addHandler(logging.StreamHandler(sys.stdout))
    entry.configure_logging("debug")
    assert len(root.handlers) == 1
    handler = root.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream is sys.stderr
    assert root.level == logging.DEBUG


def test_use_fake_flag_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert entry.use_fake(entry.parse_args(["--fake"]))
    assert not entry.use_fake(entry.parse_args([]))
    monkeypatch.setenv(entry.ENV_FAKE, "1")
    assert entry.use_fake(entry.parse_args([]))


def test_config_error_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert entry.run(["--config", str(tmp_path / "missing dir" / "c.toml"), "--fake"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "configuration error" in err


def test_serve_with_fake_closes_service(no_stdio: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    created: list[FakeDelegateService] = []

    async def factory(config: AppConfig) -> DelegateService:
        print("STRAY PRINT FROM A LIBRARY")  # must not reach stdout during startup
        svc = FakeDelegateService()
        created.append(svc)
        return svc

    assert entry.run(["--fake"], factory=factory) == 0
    assert no_stdio == ["multi-agent-delegate"]
    assert created[0].closed
    out, err = capsys.readouterr()
    assert "STRAY PRINT" not in out
    assert "STRAY PRINT" in err
    assert "ready on stdio" in err
    assert "stopped" in err


def test_fake_env_uses_fake_factory(
    no_stdio: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(entry.ENV_FAKE, "true")
    assert entry.run([]) == 0
    assert "FAKE delegate service" in capsys.readouterr().err


def test_real_factory_builds_service_offline(
    no_stdio: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "data dir" / "x.sqlite"
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        f"[storage]\npath = '{db}'\n"
        '[[providers]]\nid = "ollama"\nkind = "ollama"\nbase_url = "http://127.0.0.1:9"\nrequest_timeout_s = 2\n',
        encoding="utf-8",
    )
    assert entry.run(["--config", str(cfg)]) == 0
    assert db.exists()  # real SQLite store opened under the configured path
    assert len(no_stdio) == 1  # the server ran (stdio stubbed) and shut down cleanly


def test_factory_crash_exits_1(no_stdio: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    async def factory(config: AppConfig) -> DelegateService:
        raise RuntimeError("boom")

    assert entry.run([], factory=factory) == 1
    assert "failed to start service" in capsys.readouterr().err


def test_build_server_failure_closes_service(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from multi_agent_delegate.mcp_server import server

    svc = FakeDelegateService()

    async def factory(config: AppConfig) -> DelegateService:
        return svc

    def broken(service: DelegateService, config: AppConfig) -> MCPServer[object]:
        raise RuntimeError("bad")

    monkeypatch.setattr(server, "build_server", broken)
    assert entry.run([], factory=factory) == 1
    assert svc.closed
    assert "failed to build MCP server" in capsys.readouterr().err


def test_aclose_failure_is_logged(no_stdio: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    class Bad(FakeDelegateService):
        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    async def factory(config: AppConfig) -> DelegateService:
        return Bad()

    assert entry.run([], factory=factory) == 0
    assert "error while closing service" in capsys.readouterr().err


def test_main_raises_system_exit(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as ei:
        entry.main(["--config", str(tmp_path / "nope.toml")])
    assert ei.value.code == 2
