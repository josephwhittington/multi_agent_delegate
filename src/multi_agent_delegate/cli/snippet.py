"""``claude mcp add`` command generation with correct quoting per shell."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

Shell = Literal["powershell", "cmd", "bash"]
SHELLS: tuple[Shell, ...] = ("powershell", "cmd", "bash")
SERVER_NAME = "multi-agent-delegate"

#: PowerShell treats these as single quotes too; inside a single-quoted string each is escaped by doubling.
_PS_SINGLE_QUOTES = ("'", *(chr(c) for c in (0x2018, 0x2019, 0x201A, 0x201B)))


class SnippetError(ValueError):
    pass


def quote_bash(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def quote_powershell(s: str) -> str:
    out = s
    for q in _PS_SINGLE_QUOTES:
        out = out.replace(q, q + q)
    return "'" + out + "'"


def quote_cmd(s: str) -> str:
    if '"' in s:
        raise SnippetError('cmd.exe cannot quote a path containing a double quote (")')
    if "%" in s or "!" in s:
        raise SnippetError("cmd.exe expands % and ! even inside quotes; use PowerShell or bash for this path")
    return f'"{s}"'


def quote(shell: Shell, s: str) -> str:
    return {"powershell": quote_powershell, "cmd": quote_cmd, "bash": quote_bash}[shell](s)


def install_command(directory: str | os.PathLike[str], shell: Shell, *, scope: str = "user") -> str:
    """The exact command to register the server with Claude Code in ``shell``.

    In PowerShell the ``--`` separator is quoted: PowerShell otherwise consumes a bare ``--`` when
    ``claude`` resolves to a ``.ps1`` shim (npm installs), which would break the argument split.
    """
    sep = "'--'" if shell == "powershell" else "--"
    return (
        f"claude mcp add --scope {scope} {SERVER_NAME} {sep} "
        f"uv run --directory {quote(shell, str(directory))} {SERVER_NAME}"
    )


def detect_shell(env: Mapping[str, str] | None = None, platform: str | None = None) -> Shell:
    e = os.environ if env is None else env
    if (platform or sys.platform) != "win32" or e.get("MSYSTEM") or e.get("SHELL"):
        return "bash"
    # PowerShell prepends the per-user module dir (under the profile) to PSModulePath at startup;
    # a cmd.exe started outside PowerShell only has the machine-wide value.
    profile = e.get("USERPROFILE", "").lower()
    ps_path = e.get("PSModulePath", "").lower()
    if profile and profile in ps_path:
        return "powershell"
    return "cmd"


def project_root() -> Path:
    """Directory holding this project's pyproject.toml (the ``uv run --directory`` target)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()  # pragma: no cover - only when installed outside a checkout
