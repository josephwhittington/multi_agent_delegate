from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from multi_agent_delegate.cli import snippet

SPACED = r"C:\Users\Jane Doe\My Projects\multi_agent_delegate"
APOS = r"C:\Users\O'Brien\Dev Stuff\multi_agent_delegate"


def test_bash_quoting_round_trips() -> None:
    for path in (SPACED, APOS, "/home/a b/it's"):
        cmd = snippet.install_command(path, "bash")
        argv = shlex.split(cmd)
        assert argv == [
            "claude",
            "mcp",
            "add",
            "--scope",
            "user",
            "multi-agent-delegate",
            "--",
            "uv",
            "run",
            "--directory",
            path,
            "multi-agent-delegate",
        ]


def test_powershell_quoting() -> None:
    assert snippet.install_command(SPACED, "powershell") == (
        "claude mcp add --scope user multi-agent-delegate '--' uv run --directory "
        r"'C:\Users\Jane Doe\My Projects\multi_agent_delegate' multi-agent-delegate"
    )
    assert snippet.quote_powershell(APOS) == r"'C:\Users\O''Brien\Dev Stuff\multi_agent_delegate'"
    # Typographic single quotes are also string delimiters in PowerShell.
    assert snippet.quote_powershell("a\u2019b") == "'a\u2019\u2019b'"


def test_cmd_quoting() -> None:
    assert snippet.install_command(SPACED, "cmd") == (
        f'claude mcp add --scope user multi-agent-delegate -- uv run --directory "{SPACED}" multi-agent-delegate'
    )
    assert snippet.quote_cmd(APOS) == f'"{APOS}"'
    for bad in ('C:\\a"b', "C:\\100%\\x", "C:\\wow!"):
        with pytest.raises(snippet.SnippetError):
            snippet.quote_cmd(bad)


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell"), reason="needs Windows PowerShell")
@pytest.mark.parametrize("path", [SPACED, APOS])
def test_powershell_command_parses_to_expected_argv(path: str) -> None:
    """Run the generated line in real PowerShell with `claude` replaced by an argument echo."""
    cmd = snippet.install_command(path, "powershell")
    script = "function claude { foreach ($a in $args) { [Console]::Out.WriteLine('<' + $a + '>') } }; " + cmd
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", "-"],
        input=script,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.splitlines()
    assert out == [
        f"<{a}>"
        for a in (
            "mcp",
            "add",
            "--scope",
            "user",
            "multi-agent-delegate",
            "--",
            "uv",
            "run",
            "--directory",
            path,
            "multi-agent-delegate",
        )
    ]


@pytest.mark.parametrize(
    ("env", "platform", "expected"),
    [
        ({}, "linux", "bash"),
        ({"MSYSTEM": "MINGW64"}, "win32", "bash"),
        ({"SHELL": "/usr/bin/bash"}, "win32", "bash"),
        (
            {"USERPROFILE": r"C:\Users\me", "PSModulePath": r"C:\Users\me\Documents\WindowsPowerShell\Modules;C:\x"},
            "win32",
            "powershell",
        ),
        (
            {"USERPROFILE": r"C:\Users\me", "PSModulePath": r"C:\Program Files\WindowsPowerShell\Modules"},
            "win32",
            "cmd",
        ),
        ({}, "win32", "cmd"),
    ],
)
def test_detect_shell(env: dict[str, str], platform: str, expected: str) -> None:
    assert snippet.detect_shell(env, platform) == expected


def test_project_root_has_pyproject() -> None:
    root = snippet.project_root()
    assert (root / "pyproject.toml").is_file()
    assert Path(snippet.__file__).resolve().is_relative_to(root)


@pytest.mark.skipif(sys.platform != "win32", reason="needs cmd.exe")
@pytest.mark.parametrize("path", [SPACED, APOS])
def test_cmd_command_parses_to_expected_argv(tmp_path: Path, path: str) -> None:
    """Run the generated line through real cmd.exe with `claude` replaced by a Python argv echo."""
    echo = tmp_path / "echo dir" / "echo.py"
    echo.parent.mkdir()
    echo.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    cmd = snippet.install_command(path, "cmd")
    line = f'"{sys.executable}" "{echo}"' + cmd.removeprefix("claude")
    out = subprocess.run(
        f'cmd.exe /d /s /c "{line}"',  # a raw command line: list2cmdline would backslash-escape quotes
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    assert json.loads(out) == [
        "mcp",
        "add",
        "--scope",
        "user",
        "multi-agent-delegate",
        "--",
        "uv",
        "run",
        "--directory",
        path,
        "multi-agent-delegate",
    ]
