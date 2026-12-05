"""Configuration discovery and loading (W6).

Source order: explicit ``--config PATH`` > env ``LOCAL_DELEGATE_CONFIG`` > the per-user config
file (``%APPDATA%\\local_delegate\\config.toml`` on Windows, ``~/.config/local_delegate/config.toml``
elsewhere) > built-in defaults. The file is TOML whose structure mirrors ``AppConfig``.

NOTE: this module is mirrored byte-for-byte at ``local_delegate/cli/config.py`` because the
dependency rule forbids ``cli`` importing ``mcp_server`` (and vice versa). A unit test enforces
that the copies are identical. The integrator should move it into ``contracts`` (see the W6
contract proposal) and delete both copies.
"""

from __future__ import annotations

import os
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from local_delegate.contracts import AppConfig

ENV_CONFIG = "LOCAL_DELEGATE_CONFIG"
APP_DIR_NAME = "local_delegate"
CONFIG_FILE_NAME = "config.toml"
REDACTED = "***REDACTED***"

Origin = Literal["cli", "env", "user-file", "defaults"]


class ConfigError(Exception):
    """A configuration problem with a message that is safe and useful to print on stderr."""


@dataclass(frozen=True)
class ConfigSource:
    origin: Origin
    path: Path | None

    def describe(self) -> str:
        if self.path is None:
            return "built-in defaults (no config file found)"
        return f"{self.path} (from {self.origin})"


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _is_windows(platform: str | None) -> bool:
    return (platform or sys.platform) == "win32"


def default_config_path(env: Mapping[str, str] | None = None, platform: str | None = None) -> Path:
    e = _env(env)
    if _is_windows(platform):
        base = e.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = e.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_DIR_NAME / CONFIG_FILE_NAME


def data_dir(env: Mapping[str, str] | None = None, platform: str | None = None) -> Path:
    """Per-user data directory for the SQLite database. Not created here."""
    e = _env(env)
    if _is_windows(platform):
        base = e.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = e.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_DIR_NAME


def resolve_config_source(
    cli_path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> ConfigSource:
    if cli_path is not None and str(cli_path) != "":
        return ConfigSource("cli", Path(cli_path).expanduser())
    env_path = _env(env).get(ENV_CONFIG, "").strip()
    if env_path:
        return ConfigSource("env", Path(env_path).expanduser())
    user = default_config_path(env, platform)
    if user.is_file():
        return ConfigSource("user-file", user)
    return ConfigSource("defaults", None)


def format_validation_error(err: ValidationError) -> str:
    """One line per problem with its location; input values are never echoed (may be secrets)."""
    lines = []
    for e in err.errors(include_input=False, include_url=False):
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        lines.append(f"  - {loc}: {e['msg']}")
    return "\n".join(lines)


def parse_config_text(text: str, *, name: str = "<config>") -> AppConfig:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{name}: invalid TOML: {e}") from e
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"{name}: invalid configuration:\n{format_validation_error(e)}") from e


def resolve_storage_path(config: AppConfig, base_dir: Path) -> AppConfig:
    """Relative ``storage.path`` resolves against the user data dir (spec: StorageSpec.path)."""
    p = Path(config.storage.path).expanduser()
    if p.is_absolute():
        return config
    storage = config.storage.model_copy(update={"path": str(base_dir / p)})
    return config.model_copy(update={"storage": storage})


def load_config_with_source(
    cli_path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> tuple[AppConfig, ConfigSource]:
    source = resolve_config_source(cli_path, env, platform)
    if source.path is None:
        config = AppConfig()
    else:
        if not source.path.is_file():
            raise ConfigError(f"config file not found: {source.path} (from {source.origin})")
        try:
            text = source.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise ConfigError(f"cannot read config file {source.path}: {e}") from e
        config = parse_config_text(text, name=str(source.path))
    return resolve_storage_path(config, data_dir(env, platform)), source


def load_config(
    cli_path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
) -> AppConfig:
    return load_config_with_source(cli_path, env, platform)[0]


_SECRET_WORDS = ("api_key", "apikey", "token", "secret", "password", "passwd", "authorization")


def _redact(value: Any, key: str = "") -> Any:
    k = key.lower()
    if isinstance(value, dict):
        return {kk: _redact(vv, str(kk)) for kk, vv in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(v, key) for v in value]
    if isinstance(value, str):
        # ``*_env`` fields hold the *name* of an environment variable, not the secret itself.
        if any(w in k for w in _SECRET_WORDS) and not k.endswith("_env") and value:
            return REDACTED
        if k.endswith("url") and "@" in value:
            parts = urlsplit(value)
            if parts.username or parts.password:
                host = parts.hostname or ""
                netloc = f"{REDACTED}@{host}" + (f":{parts.port}" if parts.port else "")
                return urlunsplit(parts._replace(netloc=netloc))
    return value


def redacted_config(config: AppConfig) -> dict[str, Any]:
    """JSON-ready dump with credentials (keys, tokens, URL userinfo) masked."""
    dumped: dict[str, Any] = _redact(config.model_dump(mode="json"))
    return dumped
