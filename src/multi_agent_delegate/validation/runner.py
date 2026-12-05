"""Run a configured validation profile (build/lint/test command) with strict process hygiene.

Guarantees:

- The argument vector comes only from ``ValidationProfileSpec.argv`` (configuration), never from
  model output. It is executed with ``asyncio.create_subprocess_exec`` - no shell. The executable
  is resolved to an absolute path from the sanitised ``PATH`` (never the current directory), and
  on Windows ``.bat``/``.cmd`` targets are refused because ``CreateProcess`` would run them through
  ``cmd.exe`` and re-interpret metacharacters in the arguments.
- The child environment contains only the keys in ``env_allowlist`` (case-insensitive on Windows).
- stdin is closed; stdout and stderr are merged and only the last ``max_output_bytes`` are kept.
- Timeout and cancellation kill the whole process tree. Windows: the child is started with
  ``CREATE_NEW_PROCESS_GROUP``, assigned to a Job Object (kill-on-close), and on kill
  ``taskkill /PID <pid> /T /F`` runs first (catches processes spawned before the job assignment),
  then the job is terminated. POSIX: ``start_new_session=True`` and ``os.killpg(SIGKILL)``.
  Stray descendants that outlive a normal exit are also killed.

SECURITY - read this before enabling profiles:
    A validation command executes repository code (tests, build scripts, plugins) with the full
    rights of the user running the server. A temporary copy of the workspace is NOT a security
    sandbox, on Windows in particular: the code can read the user's files, use the network and
    start processes. ``allow_network=False`` is recorded but NOT enforced by this runner. Profiles
    therefore only run for workspaces configured ``trusted = true`` (enforced by
    ``OutputValidator``). Use OS-level isolation (VM, container, Windows Sandbox) for untrusted
    code.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from multi_agent_delegate.contracts import (
    CancellationToken,
    Clock,
    DelegateError,
    ErrorCode,
    SystemClock,
    ValidationCheck,
    ValidationProfileSpec,
)

__all__ = [
    "MAX_DETAIL_TAIL_CHARS",
    "ProfileRun",
    "resolve_executable",
    "run_profile",
    "run_profile_detailed",
    "sanitized_env",
]

#: Characters of output tail placed in ``ValidationCheck.detail`` (its max length is 4000).
MAX_DETAIL_TAIL_CHARS = 3000
_DRAIN_GRACE_S = 2.0
_POLL_S = 0.05
_KILL_WAIT_S = 10.0
_IS_WINDOWS = sys.platform == "win32"


# ---------------------------------------------------------------- environment and executable


def sanitized_env(allowlist: tuple[str, ...], environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Only allow-listed variables survive (case-insensitive match on Windows)."""
    source = os.environ if environ is None else environ
    if _IS_WINDOWS:
        wanted = {k.upper() for k in allowlist}
        return {k: v for k, v in source.items() if k.upper() in wanted}
    wanted = set(allowlist)
    return {k: v for k, v in source.items() if k in wanted}


def _path_value(env: Mapping[str, str]) -> str:
    for k, v in env.items():
        if k == "PATH" or (_IS_WINDOWS and k.upper() == "PATH"):
            return v
    return ""


def resolve_executable(name: str, env: Mapping[str, str], cwd: Path) -> Path | None:
    """Absolute path of the executable for ``argv[0]``.

    A name with a path separator is resolved relative to ``cwd`` (e.g. ``./gradlew``); a bare name
    is searched only in absolute ``PATH`` entries of the sanitised environment - never ``.``.
    """
    exts = [""]
    if _IS_WINDOWS:
        exts = ["", ".exe", ".com"] if not Path(name).suffix else [""]

    def ok(p: Path) -> bool:
        return p.is_file() and (_IS_WINDOWS or os.access(p, os.X_OK))

    if os.sep in name or (os.altsep and os.altsep in name):
        base = Path(name) if Path(name).is_absolute() else cwd / name
        for ext in exts:
            cand = base.with_name(base.name + ext)
            if ok(cand):
                return cand.absolute()
        return None
    for entry in _path_value(env).split(os.pathsep):
        if not entry or not os.path.isabs(entry):
            continue
        for ext in exts:
            cand = Path(entry) / (name + ext)
            if ok(cand):
                return cand
    return None


# ---------------------------------------------------------------- output capture


class _Tail:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.buf = bytearray()
        self.total = 0

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        self.buf += chunk
        if len(self.buf) > self.cap:
            del self.buf[: len(self.buf) - self.cap]


async def _wait_exit(proc: asyncio.subprocess.Process) -> int:
    """Wait for the *process* to exit. ``Process.wait()`` (3.12+) also waits for every pipe to
    close, which a surviving descendant holding stdout would block indefinitely."""
    # Polling is deliberate: there is no event for "process exited" independent of pipe closure.
    while proc.returncode is None:  # noqa: ASYNC110
        await asyncio.sleep(_POLL_S)
    return proc.returncode


async def _pump(stream: asyncio.StreamReader, tail: _Tail) -> None:
    while chunk := await stream.read(65536):
        tail.feed(chunk)


# ---------------------------------------------------------------- Windows job object

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.restype = wintypes.BOOL
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.TerminateJobObject.restype = wintypes.BOOL
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JOB_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _PROCESS_SET_QUOTA_AND_TERMINATE = 0x0100 | 0x0001

    class _Job:
        """Best effort: any failure leaves ``handle`` unset and we rely on taskkill alone."""

        def __init__(self, pid: int) -> None:
            self.handle: int | None = None
            job = _k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _ExtendedLimits()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            proc = _k32.OpenProcess(_PROCESS_SET_QUOTA_AND_TERMINATE, False, pid)
            ok = bool(proc) and bool(
                _k32.SetInformationJobObject(
                    job, _JOB_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
                )
            )
            ok = ok and bool(_k32.AssignProcessToJobObject(job, proc))
            if proc:
                _k32.CloseHandle(proc)
            if ok:
                self.handle = job
            else:  # pragma: no cover - depends on the host's job nesting rules
                _k32.CloseHandle(job)

        def terminate(self) -> None:
            if self.handle:
                _k32.TerminateJobObject(self.handle, 1)

        def close(self) -> None:
            if self.handle:
                _k32.CloseHandle(self.handle)  # kill-on-close: also kills any survivors
                self.handle = None


async def _kill_tree(proc: asyncio.subprocess.Process, job: Any) -> None:
    if sys.platform == "win32":
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
        with contextlib.suppress(OSError, TimeoutError):
            tk = await asyncio.create_subprocess_exec(
                str(taskkill),
                "/PID",
                str(proc.pid),
                "/T",
                "/F",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            await asyncio.wait_for(tk.wait(), _KILL_WAIT_S)
        if job is not None:
            job.terminate()
    else:  # pragma: no cover - exercised on POSIX CI
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        proc.kill()


def _reap_strays(proc: asyncio.subprocess.Process, job: Any) -> None:
    """After a normal exit, kill descendants that are still running (daemons, leaked servers)."""
    if sys.platform == "win32":
        if job is not None:
            job.terminate()
    else:  # pragma: no cover - exercised on POSIX CI
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)


# ---------------------------------------------------------------- result


@dataclass(frozen=True)
class ProfileRun:
    profile: str
    exit_code: int | None
    duration_ms: float
    output_tail: bytes
    output_total_bytes: int
    timed_out: bool = False
    start_error: str | None = None

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not (self.timed_out or self.start_error)

    def tail_text(self, max_chars: int = MAX_DETAIL_TAIL_CHARS) -> str:
        text = self.output_tail.decode("utf-8", errors="replace")
        return text[-max_chars:]

    def summary(self) -> str:
        if self.start_error:
            return f"profile {self.profile!r} could not start: {self.start_error}"
        if self.timed_out:
            return f"profile {self.profile!r} timed out; process tree killed"
        return f"profile {self.profile!r} exited with code {self.exit_code}"

    def to_check(self, redact: Mapping[str, str] | None = None) -> ValidationCheck:
        tail = self.tail_text()
        for needle, repl in (redact or {}).items():
            if needle:
                tail = tail.replace(needle, repl)
        detail = self.summary()
        if self.output_total_bytes:
            shown = len(tail.encode("utf-8", errors="replace"))
            detail += (
                f"\n--- output tail ({min(shown, self.output_total_bytes)} of {self.output_total_bytes} bytes) ---\n"
            )
            detail += tail
        return ValidationCheck(
            name=f"profile:{self.profile}",
            passed=self.passed,
            detail=detail[:4000],
            exit_code=self.exit_code,
            duration_ms=max(0.0, self.duration_ms),
        )


# ---------------------------------------------------------------- run


def _prepare(
    profile: ValidationProfileSpec, cwd: Path, environ: Mapping[str, str] | None
) -> tuple[dict[str, str], Path | None, str | None]:
    if not cwd.is_dir():
        raise DelegateError(ErrorCode.INVALID_INPUT, "validation working directory does not exist")
    env = sanitized_env(profile.env_allowlist, environ)
    exe = resolve_executable(profile.argv[0], env, cwd)
    if exe is None:
        return env, None, "executable not found on the sanitised PATH"
    if _IS_WINDOWS and exe.suffix.lower() in (".bat", ".cmd"):
        return env, None, "batch files run through cmd.exe and are refused; invoke an .exe"
    return env, exe, None


async def run_profile_detailed(
    profile: ValidationProfileSpec,
    cwd: Path,
    cancellation: CancellationToken,
    clock: Clock | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ProfileRun:
    """Run ``profile`` in ``cwd``. Raises ``DelegateError(CANCELLED)`` (after killing the tree) when
    ``cancellation`` fires; every other outcome, including timeout and start failure, is a
    ``ProfileRun``."""
    clock = clock or SystemClock()
    cancellation.raise_if_cancelled()
    start = clock.monotonic()
    env, exe, problem = _prepare(profile, cwd, environ)

    def failed_start(reason: str) -> ProfileRun:
        return ProfileRun(profile.name, None, (clock.monotonic() - start) * 1000, b"", 0, start_error=reason)

    if exe is None:
        return failed_start(problem or "executable not found")

    kwargs: dict[str, Any] = {}
    job: Any = None
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:  # pragma: no cover - exercised on POSIX CI
        kwargs["start_new_session"] = True
    try:
        proc = await asyncio.create_subprocess_exec(
            str(exe),
            *profile.argv[1:],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **kwargs,
        )
    except OSError as e:
        return failed_start(type(e).__name__)

    if sys.platform == "win32":
        job = _Job(proc.pid)
    tail = _Tail(profile.max_output_bytes)
    assert proc.stdout is not None
    pump = asyncio.create_task(_pump(proc.stdout, tail))
    waiter = asyncio.create_task(_wait_exit(proc))
    cancel_wait = asyncio.create_task(cancellation.wait())
    timed_out = cancelled = False
    try:
        done, _ = await asyncio.wait(
            {waiter, cancel_wait}, timeout=profile.timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        if waiter in done:
            _reap_strays(proc, job)
        else:
            cancelled = cancel_wait in done
            timed_out = not cancelled
            await _kill_tree(proc, job)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiter), _KILL_WAIT_S)
        # Output may still be buffered in the pipe; an orphan holding the pipe open must not hang us.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(pump), _DRAIN_GRACE_S)
    except asyncio.CancelledError:
        await _kill_tree(proc, job)
        raise
    finally:
        pending = [t for t in (pump, waiter, cancel_wait) if not t.done()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if job is not None:
            job.close()
    if cancelled:
        raise DelegateError(ErrorCode.CANCELLED, cancellation.reason or "cancelled during validation")
    return ProfileRun(
        profile=profile.name,
        exit_code=proc.returncode,
        duration_ms=(clock.monotonic() - start) * 1000,
        output_tail=bytes(tail.buf),
        output_total_bytes=tail.total,
        timed_out=timed_out,
    )


async def run_profile(
    profile: ValidationProfileSpec,
    cwd: Path,
    cancellation: CancellationToken,
    clock: Clock | None = None,
) -> ValidationCheck:
    """Run ``profile`` and return a ``ValidationCheck`` (exit code, duration, bounded output tail).
    Raises ``DelegateError(CANCELLED)`` on cancellation, after the process tree is killed."""
    run = await run_profile_detailed(profile, cwd, cancellation, clock)
    return run.to_check()
