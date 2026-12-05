"""T08: the validation runner is shell-free, env-sanitised, bounded and kills whole process trees."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode, ValidationProfileSpec
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.validation.runner import (
    ProfileRun,
    resolve_executable,
    run_profile,
    run_profile_detailed,
    sanitized_env,
)

from .conftest import pid_alive

PY = sys.executable


def profile(*args: str, timeout_s: float = 30.0, **kw: object) -> ValidationProfileSpec:
    return ValidationProfileSpec(name="t", argv=(PY, *args), timeout_s=timeout_s, **kw)  # type: ignore[arg-type]


def spawner(pidfile: Path, *, child_exits: bool = False) -> str:
    """Child script: start a grandchild that records its PID and sleeps 'forever'."""
    grandchild = (
        f"import os, pathlib, time; pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(600)"
    )
    tail = "sys.exit(0)" if child_exits else "time.sleep(600)"
    return (
        "import subprocess, sys, time, pathlib\n"
        f"subprocess.Popen([sys.executable, '-c', {grandchild!r}])\n"
        f"p = pathlib.Path({str(pidfile)!r})\n"
        "while not p.exists() or not p.read_text(): time.sleep(0.05)\n"
        "print('grandchild started', flush=True)\n"
        f"{tail}\n"
    )


async def wait_dead(pid: int, within_s: float = 10.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        await asyncio.sleep(0.1)
    return not pid_alive(pid)


def read_pid(pidfile: Path) -> int | None:
    text = pidfile.read_text() if pidfile.exists() else ""
    return int(text) if text else None


async def wait_pid(pidfile: Path, within_s: float = 20.0) -> int:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        pid = read_pid(pidfile)
        if pid is not None:
            return pid
        await asyncio.sleep(0.05)
    raise AssertionError("grandchild never started")


async def test_T08_success(tmp_path: Path) -> None:
    check = await run_profile(profile("-c", "print('ok')"), tmp_path, CancellationToken())
    assert check.passed
    assert check.exit_code == 0
    assert check.name == "profile:t"
    assert "ok" in check.detail
    assert check.duration_ms is not None


async def test_T08_failing_command_returns_evidence(tmp_path: Path) -> None:
    code = "import sys; print('FAILED test_add - assert 3 == 4'); sys.stderr.write('Traceback here\\n'); sys.exit(3)"
    check = await run_profile(profile("-c", code), tmp_path, CancellationToken(), FakeClock())
    assert not check.passed
    assert check.exit_code == 3
    assert "exited with code 3" in check.detail
    assert "FAILED test_add" in check.detail
    assert "Traceback here" in check.detail  # stderr is captured too


async def test_T08_timeout_kills_process_tree(tmp_path: Path) -> None:
    pidfile = tmp_path / "gc.pid"
    started = time.monotonic()
    result = await run_profile_detailed(profile("-c", spawner(pidfile), timeout_s=5.0), tmp_path, CancellationToken())
    assert result.timed_out
    assert not result.passed
    assert "timed out" in result.to_check().detail
    assert time.monotonic() - started < 40
    gc_pid = int(pidfile.read_text())
    assert await wait_dead(gc_pid), "grandchild survived the timeout"


async def test_T08_cancellation_kills_process_tree(tmp_path: Path) -> None:
    pidfile = tmp_path / "gc.pid"
    token = CancellationToken()
    task = asyncio.create_task(run_profile(profile("-c", spawner(pidfile), timeout_s=60.0), tmp_path, token))
    gc_pid = await wait_pid(pidfile)
    await asyncio.sleep(0.3)
    token.cancel("user cancelled")
    with pytest.raises(DelegateError) as ei:
        await task
    assert ei.value.code is ErrorCode.CANCELLED
    assert await wait_dead(gc_pid), "grandchild survived cancellation"


async def test_T08_task_cancellation_kills_process_tree(tmp_path: Path) -> None:
    pidfile = tmp_path / "gc.pid"
    task = asyncio.create_task(
        run_profile(profile("-c", spawner(pidfile), timeout_s=60.0), tmp_path, CancellationToken())
    )
    gc_pid = await wait_pid(pidfile)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await wait_dead(gc_pid), "grandchild survived task cancellation"


async def test_T08_stray_descendants_reaped_after_normal_exit(tmp_path: Path) -> None:
    pidfile = tmp_path / "gc.pid"
    result = await run_profile_detailed(
        profile("-c", spawner(pidfile, child_exits=True), timeout_s=30.0), tmp_path, CancellationToken()
    )
    assert result.exit_code == 0
    assert result.duration_ms < 15_000, "runner waited for the orphan instead of the child"
    assert await wait_dead(int(pidfile.read_text())), "leaked background process survived"


async def test_T08_precancelled_never_spawns(tmp_path: Path) -> None:
    token = CancellationToken()
    token.cancel()
    marker = tmp_path / "ran"
    with pytest.raises(DelegateError) as ei:
        await run_profile(profile("-c", f"open({str(marker)!r}, 'w')"), tmp_path, token)
    assert ei.value.code is ErrorCode.CANCELLED
    assert not marker.exists()


async def test_T08_env_is_sanitised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LD_TEST_SECRET", "s3cr3t-value")
    code = "import os; print('SECRET=' + repr(os.environ.get('LD_TEST_SECRET')))"
    check = await run_profile(profile("-c", code), tmp_path, CancellationToken())
    assert check.passed, check.detail
    assert "SECRET=None" in check.detail
    assert "s3cr3t-value" not in check.detail
    # positive control: an allow-listed variable is passed through
    allow = (*ValidationProfileSpec.model_fields["env_allowlist"].default, "LD_TEST_SECRET")
    check = await run_profile(profile("-c", code, env_allowlist=allow), tmp_path, CancellationToken())
    assert "s3cr3t-value" in check.detail


def test_T08_sanitized_env_function() -> None:
    env = sanitized_env(("PATH", "keep"), {"PATH": "p", "keep": "1", "DROP": "x"})
    assert "DROP" not in env
    assert env["PATH"] == "p"


async def test_T08_output_cap_enforced(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('A' * 300000 + 'END'); sys.stdout.flush()"
    result = await run_profile_detailed(profile("-c", code, max_output_bytes=1024), tmp_path, CancellationToken())
    assert result.passed
    assert len(result.output_tail) == 1024
    assert result.output_tail.endswith(b"END")
    assert result.output_total_bytes >= 300003
    check = result.to_check()
    assert len(check.detail) <= 4000
    assert "of 300003 bytes" in check.detail


async def test_T08_shell_metacharacters_are_literal(tmp_path: Path) -> None:
    args = ["a;b", "&& echo pwned > owned.txt", "|", ">x", "$(whoami)", "%PATH%", "`id`", '"q"', "a b", "^&<>"]
    code = "import json, sys; print('ARGS=' + json.dumps(sys.argv[1:]))"
    check = await run_profile(profile("-c", code, *args), tmp_path, CancellationToken())
    assert check.passed, check.detail
    line = next(ln for ln in check.detail.splitlines() if ln.startswith("ARGS="))
    assert json.loads(line[5:]) == args
    assert not (tmp_path / "owned.txt").exists()
    assert not (tmp_path / "x").exists()


async def test_T08_missing_executable(tmp_path: Path) -> None:
    spec = ValidationProfileSpec(name="t", argv=("definitely-not-a-real-tool-xyz",))
    check = await run_profile(spec, tmp_path, CancellationToken())
    assert not check.passed
    assert check.exit_code is None
    assert "could not start" in check.detail


async def test_T08_missing_cwd(tmp_path: Path) -> None:
    with pytest.raises(DelegateError) as ei:
        await run_profile(profile("-c", "pass"), tmp_path / "nope", CancellationToken())
    assert ei.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.skipif(sys.platform != "win32", reason="Windows batch-file rule")
async def test_T08_batch_files_refused(tmp_path: Path) -> None:
    (tmp_path / "run.bat").write_text("@echo hi\n")
    spec = ValidationProfileSpec(name="t", argv=("./run.bat", "a&b"))
    check = await run_profile(spec, tmp_path, CancellationToken())
    assert not check.passed
    assert "batch files" in check.detail


def test_T08_resolution_never_uses_cwd(tmp_path: Path) -> None:
    exe_name = Path(PY).name
    (tmp_path / exe_name).write_bytes(b"fake")
    # executable bit: POSIX resolution requires X_OK, and a runnable decoy in the cwd makes the
    # "never searches '.'" assertions below meaningful
    (tmp_path / exe_name).chmod(0o755)
    # bare name: only absolute PATH entries are searched, never '.' or the cwd
    assert resolve_executable(Path(PY).stem, {"PATH": "."}, tmp_path) is None
    assert resolve_executable(Path(PY).stem, {}, tmp_path) is None
    found = resolve_executable(Path(PY).stem, {"PATH": str(Path(PY).parent)}, tmp_path)
    assert found is not None
    assert found.parent == Path(PY).parent
    # explicit relative path with a separator resolves against cwd
    rel = resolve_executable("./" + exe_name, {}, tmp_path)
    assert rel == (tmp_path / exe_name).absolute()
    assert resolve_executable("./missing", {}, tmp_path) is None


def test_T08_profile_run_redaction_and_summary() -> None:
    run = ProfileRun("p", 1, 5.0, b"error in C:\\tmp\\copy\\x.py", 25)
    check = run.to_check({"C:\\tmp\\copy": "<workspace-copy>", "": "ignored"})
    assert "<workspace-copy>\\x.py" in check.detail
    assert "C:\\tmp\\copy" not in check.detail
    started = ProfileRun("p", None, 1.0, b"", 0, start_error="nope")
    assert started.to_check().detail == "profile 'p' could not start: nope"
