"""T07/T08 for the shared process runner: stdin, separate streams, head cap, floods, tree kill."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode
from multi_agent_delegate.process import ProcessRun, run_process, sanitized_env
from tests.security.validation.conftest import pid_alive

PY = sys.executable
ENV = sanitized_env(("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE"))


async def run(code: str, tmp: Path, **kw: object) -> ProcessRun:
    params: dict[str, object] = {"cwd": tmp, "env": ENV, "timeout_s": 30.0, "cancellation": CancellationToken()}
    params.update(kw)
    return await run_process((PY, "-c", code), **params)  # type: ignore[arg-type]


async def test_stdin_is_delivered_and_closed(tmp_path: Path) -> None:
    code = "import sys; data = sys.stdin.buffer.read(); sys.stdout.buffer.write(data[::-1])"
    r = await run(code, tmp_path, stdin=b"abc")
    assert r.ok
    assert r.stdout == b"cba"


async def test_no_stdin_means_eof(tmp_path: Path) -> None:
    r = await run("import sys; print(len(sys.stdin.read()))", tmp_path)
    assert r.stdout_text().strip() == "0"


async def test_stdout_and_stderr_kept_separately(tmp_path: Path) -> None:
    code = "import sys; print('OUT'); print('ERR', file=sys.stderr); sys.exit(3)"
    r = await run(code, tmp_path)
    assert r.exit_code == 3
    assert r.stdout_text().strip() == "OUT"
    assert r.stderr_text().strip() == "ERR"
    assert not r.ok


async def test_stdout_flood_is_cut_at_head_and_process_killed(tmp_path: Path) -> None:
    code = "import sys\nsys.stdout.write('HEAD')\nwhile True: sys.stdout.write('x' * 65536)"
    t = time.monotonic()
    r = await run(code, tmp_path, max_stdout_bytes=100_000)
    assert time.monotonic() - t < 20
    assert r.stdout_overflow
    assert r.stdout.startswith(b"HEAD")
    assert len(r.stdout) == 100_000
    assert not r.ok


async def test_stderr_flood_keeps_bounded_tail_without_failing(tmp_path: Path) -> None:
    code = "import sys\nfor i in range(2000): sys.stderr.write('e' * 1000)\nsys.stderr.write('END')\nprint('ok')"
    r = await run(code, tmp_path, max_stderr_bytes=4096)
    assert r.ok
    assert len(r.stderr_tail) == 4096
    assert r.stderr_tail.endswith(b"END")
    assert r.stderr_total_bytes > 2_000_000


async def test_unicode_split_at_cap_decodes_safely(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.buffer.write('é'.encode() * 10)"
    r = await run(code, tmp_path, max_stdout_bytes=5)
    assert r.stdout_overflow
    text = r.stdout_text()
    assert text.startswith("éé")
    assert text.endswith("�")


async def test_timeout_kills_tree(tmp_path: Path) -> None:
    pidfile = tmp_path / "gc.pid"
    gc = f"import os, pathlib, time; pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(600)"
    code = (
        "import subprocess, sys, time, pathlib\n"
        f"subprocess.Popen([sys.executable, '-c', {gc!r}])\n"
        f"p = pathlib.Path({str(pidfile)!r})\n"
        "while not p.exists() or not p.read_text(): time.sleep(0.05)\n"
        "time.sleep(600)\n"
    )
    r = await run(code, tmp_path, timeout_s=3.0)
    assert r.timed_out
    assert r.kill_confirmed
    pid = int(pidfile.read_text())
    for _ in range(100):
        if not pid_alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not pid_alive(pid)


async def test_cancel_wins_over_late_success(tmp_path: Path) -> None:
    token = CancellationToken()
    task = asyncio.create_task(run("import time; time.sleep(2); print('done')", tmp_path, cancellation=token))
    await asyncio.sleep(0.5)
    token.cancel("user cancel")
    with pytest.raises(DelegateError) as ei:
        await task
    assert ei.value.code is ErrorCode.CANCELLED


async def test_precancelled_never_spawns(tmp_path: Path) -> None:
    token = CancellationToken()
    token.cancel("x")
    marker = tmp_path / "ran"
    with pytest.raises(DelegateError):
        await run(f"open({str(marker)!r}, 'w').close()", tmp_path, cancellation=token)
    assert not marker.exists()


async def test_hard_task_cancel_kills_child(tmp_path: Path) -> None:
    pidfile = tmp_path / "c.pid"
    code = f"import os, pathlib, time; pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(600)"
    task = asyncio.create_task(run(code, tmp_path))
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text():
            break
        await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = int(pidfile.read_text())
    for _ in range(100):
        if not pid_alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not pid_alive(pid)


async def test_relative_executable_refused(tmp_path: Path) -> None:
    r = await run_process(
        ("python", "-c", "pass"), cwd=tmp_path, env=ENV, timeout_s=5, cancellation=CancellationToken()
    )
    assert r.start_error is not None
    assert not r.ok


async def test_missing_cwd_rejected(tmp_path: Path) -> None:
    with pytest.raises(DelegateError) as ei:
        await run("pass", tmp_path / "nope")
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_launch_failure_reported(tmp_path: Path) -> None:
    missing = str(tmp_path / ("missing.exe" if sys.platform == "win32" else "missing"))
    r = await run_process((missing,), cwd=tmp_path, env=ENV, timeout_s=5, cancellation=CancellationToken())
    assert r.start_error is not None


async def test_env_is_exactly_what_was_passed(tmp_path: Path) -> None:
    env = {**ENV, "ONLY_ME": "1"}
    code = "import os; print(sorted(k for k in os.environ if k.startswith('ONLY_') or k == 'SECRET_X'))"
    r = await run_process((PY, "-c", code), cwd=tmp_path, env=env, timeout_s=10, cancellation=CancellationToken())
    assert r.stdout_text().strip() == "['ONLY_ME']"
