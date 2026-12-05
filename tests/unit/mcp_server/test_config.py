from __future__ import annotations

from pathlib import Path

import pytest

import local_delegate.cli.config as cli_config
from local_delegate.mcp_server import config as cfg

VALID = """
default_workspace = "ws"
[[workspaces]]
id = "ws"
root = 'C:\\Users\\me\\My Projects\\ws'
[limits]
max_return_tokens = 500
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_cli_mirror_is_identical() -> None:
    a = Path(cfg.__file__).read_bytes()
    b = Path(cli_config.__file__).read_bytes()
    assert a == b, "cli/config.py must stay a byte-identical mirror of mcp_server/config.py"


def test_default_paths_windows() -> None:
    env = {"APPDATA": "C:\\Users\\A B\\AppData\\Roaming", "LOCALAPPDATA": "C:\\Users\\A B\\AppData\\Local"}
    assert cfg.default_config_path(env, "win32") == Path(env["APPDATA"]) / "local_delegate" / "config.toml"
    assert cfg.data_dir(env, "win32") == Path(env["LOCALAPPDATA"]) / "local_delegate"


def test_default_paths_windows_fallback_home() -> None:
    assert (
        cfg.default_config_path({}, "win32") == Path.home() / "AppData" / "Roaming" / "local_delegate" / "config.toml"
    )
    assert cfg.data_dir({}, "win32") == Path.home() / "AppData" / "Local" / "local_delegate"


def test_default_paths_posix() -> None:
    assert cfg.default_config_path({}, "linux") == Path.home() / ".config" / "local_delegate" / "config.toml"
    assert cfg.data_dir({}, "linux") == Path.home() / ".local" / "share" / "local_delegate"
    env = {"XDG_CONFIG_HOME": "/x/cfg", "XDG_DATA_HOME": "/x/data"}
    assert cfg.default_config_path(env, "darwin") == Path("/x/cfg/local_delegate/config.toml")
    assert cfg.data_dir(env, "darwin") == Path("/x/data/local_delegate")


def test_precedence_cli_over_env_over_user_file_over_defaults(tmp_path: Path) -> None:
    appdata = tmp_path / "app data"
    env = {"APPDATA": str(appdata), "LOCALAPPDATA": str(tmp_path / "local")}
    user = _write(appdata / "local_delegate" / "config.toml", "[limits]\nmax_return_tokens = 111\n")
    env_file = _write(tmp_path / "env dir" / "c.toml", "[limits]\nmax_return_tokens = 222\n")
    cli_file = _write(tmp_path / "cli dir" / "c.toml", "[limits]\nmax_return_tokens = 333\n")

    c, s = cfg.load_config_with_source(cli_file, {**env, cfg.ENV_CONFIG: str(env_file)}, "win32")
    assert (c.limits.max_return_tokens, s.origin) == (333, "cli")
    c, s = cfg.load_config_with_source(None, {**env, cfg.ENV_CONFIG: str(env_file)}, "win32")
    assert (c.limits.max_return_tokens, s.origin) == (222, "env")
    c, s = cfg.load_config_with_source(None, {**env, cfg.ENV_CONFIG: "  "}, "win32")
    assert (c.limits.max_return_tokens, s.origin) == (111, "user-file")
    user.unlink()
    c, s = cfg.load_config_with_source(None, env, "win32")
    assert (c.limits.max_return_tokens, s.origin) == (2000, "defaults")
    assert s.path is None
    assert "defaults" in s.describe()


def test_valid_file_with_spaces_and_storage_resolution(tmp_path: Path) -> None:
    f = _write(tmp_path / "dir with spaces" / "config.toml", VALID)
    env = {"LOCALAPPDATA": str(tmp_path / "local app")}
    c, s = cfg.load_config_with_source(str(f), env, "win32")
    assert c.default_workspace == "ws"
    assert c.workspaces[0].root == "C:\\Users\\me\\My Projects\\ws"
    assert c.storage.path == str(tmp_path / "local app" / "local_delegate" / "local_delegate.sqlite")
    assert str(f) in s.describe()
    assert cfg.load_config(str(f), env, "win32") == c


def test_absolute_storage_path_untouched(tmp_path: Path) -> None:
    db = tmp_path / "db.sqlite"
    f = _write(tmp_path / "c.toml", f"[storage]\npath = '{db}'\n")
    assert cfg.load_config(f, {}, "win32").storage.path == str(db)


def test_missing_explicit_file(tmp_path: Path) -> None:
    with pytest.raises(cfg.ConfigError, match="config file not found"):
        cfg.load_config(tmp_path / "nope.toml", {}, "win32")
    with pytest.raises(cfg.ConfigError, match="from env"):
        cfg.load_config(None, {cfg.ENV_CONFIG: str(tmp_path / "nope.toml")}, "win32")


def test_invalid_toml(tmp_path: Path) -> None:
    f = _write(tmp_path / "c.toml", "this is = = not toml")
    with pytest.raises(cfg.ConfigError, match="invalid TOML"):
        cfg.load_config(f, {}, "win32")


def test_unreadable_file(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(cfg.ConfigError, match="cannot read"):
        cfg.load_config(f, {}, "win32")


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("bogus_key = 1\n", "bogus_key"),
        ('default_workspace = "missing"\n', "default_workspace is not a configured workspace"),
        ("[limits]\nmax_return_tokens = 5\n", "limits.max_return_tokens"),
        ('[[providers]]\nid = "p"\nkind = "nope"\n', "providers.0.kind"),
    ],
)
def test_validation_errors_are_clear(tmp_path: Path, text: str, needle: str) -> None:
    f = _write(tmp_path / "c.toml", text)
    with pytest.raises(cfg.ConfigError) as ei:
        cfg.load_config(f, {}, "win32")
    assert "invalid configuration" in str(ei.value)
    assert needle in str(ei.value)


def test_validation_error_does_not_echo_values(tmp_path: Path) -> None:
    f = _write(tmp_path / "c.toml", '[[providers]]\nid = "p"\nkind = "SUPERSECRETVALUE"\n')
    with pytest.raises(cfg.ConfigError) as ei:
        cfg.load_config(f, {}, "win32")
    assert "SUPERSECRETVALUE" not in str(ei.value)


def test_redaction() -> None:
    c = cfg.parse_config_text(
        '[[providers]]\nid = "lm"\nkind = "openai_compat"\nbase_url = "http://user:pw@10.0.0.5:1234/v1"\n'
        'remote = true\napi_key_env = "LM_KEY"\n'
    )
    red = cfg.redacted_config(c)
    p = red["providers"][0]
    assert p["base_url"] == f"http://{cfg.REDACTED}@10.0.0.5:1234/v1"
    assert p["api_key_env"] == "LM_KEY"  # the variable *name*, not a secret
    assert cfg._redact({"api_key": "sk-123", "nested": [{"token": "t"}], "x_url": "http://h/@a"}) == {
        "api_key": cfg.REDACTED,
        "nested": [{"token": cfg.REDACTED}],
        "x_url": "http://h/@a",
    }
