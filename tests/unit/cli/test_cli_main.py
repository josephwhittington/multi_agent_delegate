from __future__ import annotations

import io
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from multi_agent_delegate.cli import __main__ as cli
from multi_agent_delegate.contracts import AppConfig, DelegateError, DelegateService, ErrorCode
from multi_agent_delegate.contracts.config_loader import parse_config_text
from multi_agent_delegate.contracts.fakes import FakeDelegateService
from multi_agent_delegate.contracts.models import MetricsQuery, MetricsSummary, ModelProfile, ProviderHealth


def run(argv: Sequence[str], factory: cli.ServiceFactory | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def factory_of(svc: DelegateService) -> cli.ServiceFactory:
    async def f(config: AppConfig) -> DelegateService:
        return svc

    return f


def _cfg(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "cfg dir" / "config.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------- doctor


def test_doctor_fake_ok(tmp_path: Path) -> None:
    ws = tmp_path / "work space"
    ws.mkdir()
    cfg = _cfg(
        tmp_path,
        f'default_workspace = "w"\n[[workspaces]]\nid = "w"\nroot = {json.dumps(str(ws))}\n'
        f'[[workspaces]]\nid = "gone"\nroot = {json.dumps(str(tmp_path / "gone"))}\n',
    )
    code, out, _ = run(["--fake", "--config", str(cfg), "doctor"])
    assert code == 0
    assert "[OK  ] fake version=fake-1" in out
    assert "fake/fake-small" in out
    assert "[ok]" in out
    assert "[MISSING]" in out
    assert "FAKE" in out
    assert out.rstrip().endswith("result: OK")


def test_doctor_options_after_subcommand(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "")
    code, out, _ = run(["doctor", "--fake", "--config", str(cfg)])
    assert code == 0
    assert str(cfg) in out


class Unhealthy(FakeDelegateService):
    async def health(self) -> Sequence[ProviderHealth]:
        return [ProviderHealth(provider_id="ollama", healthy=False, detail="connection refused")]


def test_doctor_unhealthy_exits_1() -> None:
    svc = Unhealthy()
    code, out, _ = run(["doctor"], factory_of(svc))
    assert code == 1
    assert "[FAIL] ollama (connection refused)" in out
    assert "no healthy provider" in out
    assert svc.closed


class HealthRaises(FakeDelegateService):
    async def health(self) -> Sequence[ProviderHealth]:
        raise DelegateError(ErrorCode.PROVIDER_ERROR, "down")


def test_doctor_health_error_exits_1() -> None:
    code, out, _ = run(["doctor"], factory_of(HealthRaises()))
    assert code == 1
    assert "PROVIDER_ERROR: down" in out


class ModelsRaise(FakeDelegateService):
    async def list_models(self) -> Sequence[ModelProfile]:
        raise DelegateError(ErrorCode.MODEL_UNAVAILABLE, "no models")


def test_doctor_models_error_still_reports_health() -> None:
    code, out, _ = run(["doctor"], factory_of(ModelsRaise()))
    assert code == 0
    assert "MODEL_UNAVAILABLE" in out


def test_doctor_real_service_with_unreachable_provider(tmp_path: Path) -> None:
    """Builds the real service (offline: provider points at a closed local port)."""
    db = tmp_path / "db dir" / "x.sqlite"
    cfg = _cfg(
        tmp_path,
        f"[storage]\npath = {json.dumps(str(db))}\n"
        '[[providers]]\nid = "ollama"\nkind = "ollama"\nbase_url = "http://127.0.0.1:9"\nrequest_timeout_s = 2\n',
    )
    code, out, _err = run(["--config", str(cfg), "doctor"])
    assert code != 0
    assert "ollama" in out
    assert db.exists()


@pytest.mark.parametrize(
    ("exc", "needle"),
    [(DelegateError(ErrorCode.ACCESS_DENIED, "x"), "service error: ACCESS_DENIED"), (OSError("io"), "OSError")],
)
def test_doctor_factory_errors(exc: Exception, needle: str) -> None:
    async def f(config: AppConfig) -> DelegateService:
        raise exc

    code, _, err = run(["doctor"], f)
    assert code == 1
    assert needle in err


def test_doctor_config_error_exits_2(tmp_path: Path) -> None:
    code, _, err = run(["--config", str(tmp_path / "missing.toml"), "doctor"])
    assert code == 2
    assert "configuration error" in err


def test_fake_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cli.ENV_FAKE, "1")
    code, out, _ = run(["doctor"])
    assert code == 0
    assert "FAKE" in out


# ---------------------------------------------------------------- config


def test_config_init_writes_valid_example(tmp_path: Path) -> None:
    target = tmp_path / "new dir" / "config.toml"
    code, out, _ = run(["config", "init", str(target)])
    assert code == 0
    assert str(target) in out
    text = target.read_text(encoding="utf-8")
    assert text == cli.EXAMPLE_CONFIG
    tomllib.loads(text)
    assert parse_config_text(text).providers[0].id == "ollama"


def test_example_config_commented_sections_are_valid() -> None:
    """Uncommenting the documented examples must still produce a valid config."""
    lines = []
    for ln in cli.EXAMPLE_CONFIG.splitlines():
        stripped = ln[2:] if ln.startswith("# ") else ln
        key = stripped.split("=")[0].strip()
        if ln.startswith("# ") and (
            stripped.startswith("[[")
            or key in {"id", "root", "trusted", "name", "argv", "timeout_s", "default_workspace"}
        ):
            lines.append(stripped.split("  #")[0])
        else:
            lines.append(ln)
    cfg = parse_config_text("\n".join(lines))
    assert cfg.default_workspace == "myproj"
    assert cfg.workspaces[0].root == "C:\\Users\\me\\My Projects\\myproj"
    assert cfg.validation_profiles[0].argv == ("uv", "run", "pytest", "-q")


def test_config_init_default_location_and_no_overwrite(isolated_env: Path) -> None:
    code, _, _ = run(["config", "init"])
    assert code == 0
    target = isolated_env / "appdata" / "multi_agent_delegate" / "config.toml"
    if not target.exists():  # POSIX runners use XDG_CONFIG_HOME
        target = isolated_env / "xdg_config_home" / "multi_agent_delegate" / "config.toml"
    assert target.is_file()
    target.write_text("# mine\n", encoding="utf-8")
    code, _, err = run(["config", "init"])
    assert code == 1
    assert "refusing to overwrite" in err
    assert target.read_text(encoding="utf-8") == "# mine\n"
    code, _, _ = run(["config", "init", "--force"])
    assert code == 0
    assert target.read_text(encoding="utf-8") == cli.EXAMPLE_CONFIG


def test_config_init_uses_global_config_path(tmp_path: Path) -> None:
    target = tmp_path / "g.toml"
    assert run(["--config", str(target), "config", "init"])[0] == 0
    assert target.is_file()


def test_config_init_write_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    code, _, err = run(["config", "init", str(blocker / "sub" / "c.toml")])
    assert code == 1
    assert "cannot write" in err


def test_config_validate(tmp_path: Path) -> None:
    good = _cfg(tmp_path, "[limits]\nmax_return_tokens = 300\n")
    code, out, _ = run(["config", "validate", "--config", str(good)])
    assert code == 0
    assert out.startswith("OK: ")
    bad = _cfg(tmp_path, "[limits]\nmax_return_tokens = 1\n")
    code, _, err = run(["config", "validate", "--config", str(bad)])
    assert code == 2
    assert "limits.max_return_tokens" in err


def test_config_show_redacts(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        'allow_remote = true\n[[providers]]\nid = "lm"\nkind = "openai_compat"\n'
        'base_url = "https://me:hunter2@llm.example:8443/v1"\nremote = true\napi_key_env = "LM_KEY"\n',
    )
    code, out, _ = run(["config", "show", "--config", str(cfg)])
    assert code == 0
    data: dict[str, Any] = json.loads(out)
    assert "hunter2" not in out
    assert data["config"]["providers"][0]["base_url"].startswith("https://***REDACTED***@llm.example:8443")
    assert data["config"]["providers"][0]["api_key_env"] == "LM_KEY"
    assert str(cfg) in data["source"]


def test_config_show_error(tmp_path: Path) -> None:
    assert run(["config", "show", "--config", str(tmp_path / "x.toml")])[0] == 2


# ---------------------------------------------------------------- install-snippet


def test_install_snippet_all_shells_with_spaces_and_apostrophe(tmp_path: Path) -> None:
    proj = tmp_path / "My Projects" / "O'Brien multi_agent_delegate"
    proj.mkdir(parents=True)
    code, out, _ = run(["install-snippet", "--shell", "all", "--directory", str(proj)])
    assert code == 0
    p = str(proj.resolve())
    assert "# powershell" in out
    assert "REM cmd" in out
    assert "--directory '" + p.replace("'", "''") + "' multi-agent-delegate" in out
    assert f'--directory "{p}" multi-agent-delegate' in out
    assert "--directory '" + p.replace("'", "'\\''") + "' multi-agent-delegate" in out
    assert "claude mcp add --scope user multi-agent-delegate '--' uv run" in out


def test_install_snippet_single_shell_default_directory() -> None:
    code, out, err = run(["install-snippet", "--shell", "bash"])
    assert code == 0
    assert len(out.strip().splitlines()) == 1
    assert out.startswith("claude mcp add --scope user multi-agent-delegate -- uv run --directory '")
    assert "command for bash" in err


def test_install_snippet_detects_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "detect_shell", lambda: "powershell")
    code, out, _ = run(["install-snippet"])
    assert code == 0
    assert "'--'" in out


def test_install_snippet_cmd_unquotable(tmp_path: Path) -> None:
    proj = tmp_path / "100%"
    proj.mkdir()
    code, _, err = run(["install-snippet", "--shell", "cmd", "--directory", str(proj)])
    assert code == 2
    assert "cannot build command" in err


# ---------------------------------------------------------------- stats


def test_stats_fake() -> None:
    code, out, _ = run(["--fake", "stats", "--since", "0", "--task-type", "summarize"])
    assert code == 0
    data = json.loads(out)
    assert data["jobs"] == 0
    assert data["p50_total_ms"] is None


class Metrics(FakeDelegateService):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[MetricsQuery] = []

    async def metrics(self, query: MetricsQuery) -> MetricsSummary:
        self.queries.append(query)
        if query.task_type is None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "db locked")
        return await super().metrics(query)


def test_stats_passes_query_and_reports_errors() -> None:
    svc = Metrics()
    assert run(["stats", "--since", "5", "--task-type", "extract"], factory_of(svc))[0] == 0
    assert svc.queries[0].since == 5.0
    assert svc.queries[0].task_type is not None
    code, _, err = run(["stats"], factory_of(Metrics()))
    assert code == 1
    assert "STORAGE_ERROR" in err


def test_stats_service_unavailable_and_config_error(tmp_path: Path) -> None:
    async def f(config: AppConfig) -> DelegateService:
        raise NotImplementedError("later")

    assert run(["stats"], f)[0] == 1
    assert run(["--config", str(tmp_path / "x.toml"), "stats"])[0] == 2


def test_real_factory_prepares_data_dir(tmp_path: Path) -> None:
    import anyio

    db = tmp_path / "d d" / "x.sqlite"
    cfg = AppConfig.model_validate(
        {
            "storage": {"path": str(db)},
            "providers": [{"id": "ollama", "kind": "ollama", "base_url": "http://127.0.0.1:9", "request_timeout_s": 2}],
        }
    )

    async def build_and_close() -> None:
        svc = await cli.real_factory(cfg)
        await svc.aclose()

    anyio.run(build_and_close)
    assert db.parent.is_dir()
    assert db.exists()
