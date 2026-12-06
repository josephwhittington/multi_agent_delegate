"""Run one external process with strict hygiene. Used by validation profiles and agent CLIs (AGY).

Guarantees:

- Argument vector only, no shell. ``argv[0]`` must already be an absolute path chosen by trusted
  configuration; callers resolve it with :func:`resolve_executable` (never the current directory).
- The child environment is exactly the mapping the caller passes (build it with
  :func:`sanitized_env`); nothing is inherited implicitly.
- stdin is either closed immediately or fed a bounded byte string and then closed.
- stdout and stderr are drained concurrently. stdout is kept from the *start* (``stdout_keep="head"``)
  and the run is killed as soon as it exceeds ``max_stdout_bytes`` (``stdout_overflow=True``), or kept
  as a tail (``"tail"``, for build/test logs). stderr always keeps a bounded tail.
- Timeout and cancellation kill the whole process tree. Windows: ``CREATE_NEW_PROCESS_GROUP``, a
  Job Object (kill-on-close) assigned right after spawn, ``taskkill /T /F`` first (it also catches
  descendants spawned before the job assignment - the only race window), then the job is
  terminated. POSIX: a new session and ``killpg(SIGKILL)``. Descendants that outlive a normal exit
  are killed too. If the child still has not exited after the kill, ``kill_confirmed`` is False and
  the caller must not reuse the slot.
- ``asyncio.CancelledError`` (hard cancel of the awaiting task) also kills the tree before
  propagating; cancellation via the token raises ``DelegateError(CANCELLED)`` after the kill, so a
  late successful exit can never win over a cancel.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from multi_agent_delegate.contracts import CancellationToken, Clock, DelegateError, ErrorCode, SystemClock

__all__ = ["ProcessRun", "resolve_executable", "run_process", "sanitized_env"]

_DRAIN_GRACE_S = 2.0
_POLL_S = 0.05
_KILL_WAIT_S = 10.0
_IS_WINDOWS = sys.platform == "win32"


# ---------------------------------------------------------------- environment and executable


def sanitized_env(allowlist: Sequence[str], environ: Mapping[str, str] | None = None) -> dict[str, str]:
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
        self.overflow = False

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        self.buf += chunk
        if len(self.buf) > self.cap:
            self.overflow = True
            del self.buf[: len(self.buf) - self.cap]


class _Head:
    """Keep the first ``cap`` bytes; signal overflow so the caller can stop the process."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.buf = bytearray()
        self.total = 0
        self.overflow = False
        self.overflowed = asyncio.Event()

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.cap - len(self.buf)
        if room > 0:
            self.buf += chunk[:room]
        if self.total > self.cap and not self.overflow:
            self.overflow = True
            self.overflowed.set()


async def _pump(stream: asyncio.StreamReader, sink: _Tail | _Head) -> None:
    while chunk := await stream.read(65536):
        sink.feed(chunk)


async def _feed_stdin(proc: asyncio.subprocess.Process, data: bytes) -> None:
    assert proc.stdin is not None
    with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
        proc.stdin.write(data)
        await proc.stdin.drain()
    with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
        proc.stdin.close()


async def _wait_exit(proc: asyncio.subprocess.Process) -> int:
    """Wait for the *process* to exit. ``Process.wait()`` (3.12+) also waits for every pipe to
    close, which a surviving descendant holding stdout would block indefinitely."""
    # Polling is deliberate: there is no event for "process exited" independent of pipe closure.
    while proc.returncode is None:  # noqa: ASYNC110
        await asyncio.sleep(_POLL_S)
    return proc.returncode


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
class ProcessRun:
    exit_code: int | None
    duration_ms: float
    #: Captured stdout (head or tail per ``stdout_keep``); stderr too when ``merge_stderr``.
    stdout: bytes
    stdout_total_bytes: int
    stderr_tail: bytes = b""
    stderr_total_bytes: int = 0
    stdout_overflow: bool = False
    timed_out: bool = False
    start_error: str | None = None
    #: False when the child was still alive after the kill attempt (quarantine the slot).
    kill_confirmed: bool = True

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not (self.timed_out or self.start_error or self.stdout_overflow)

    def stdout_text(self) -> str:
        return self.stdout.decode("utf-8", errors="replace")

    def stderr_text(self) -> str:
        return self.stderr_tail.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- run


def _check_cwd(cwd: Path) -> None:
    if not cwd.is_dir():
        raise DelegateError(ErrorCode.INVALID_INPUT, "working directory does not exist")


async def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    cancellation: CancellationToken,
    stdin: bytes | None = None,
    max_stdout_bytes: int = 1024 * 1024,
    max_stderr_bytes: int = 64 * 1024,
    stdout_keep: Literal["head", "tail"] = "head",
    merge_stderr: bool = False,
    clock: Clock | None = None,
) -> ProcessRun:
    """Run ``argv`` (``argv[0]`` an absolute executable path) in ``cwd`` with exactly ``env``.

    Raises ``DelegateError(CANCELLED)`` (after killing the tree) when ``cancellation`` fires; every
    other outcome - timeout, output overflow, start failure - is a :class:`ProcessRun`."""
    clock = clock or SystemClock()
    cancellation.raise_if_cancelled()
    start = clock.monotonic()

    def failed_start(reason: str) -> ProcessRun:
        return ProcessRun(None, (clock.monotonic() - start) * 1000, b"", 0, start_error=reason)

    if not argv or not Path(argv[0]).is_absolute():
        return failed_start("executable must be an absolute path")
    _check_cwd(cwd)

    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:  # pragma: no cover - exercised on POSIX CI
        kwargs["start_new_session"] = True
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=dict(env),
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
            **kwargs,
        )
    except OSError as e:
        return failed_start(type(e).__name__)

    job: Any = None
    if sys.platform == "win32":  # statement form: mypy skips the branch on other platforms
        job = _Job(proc.pid)
    out: _Tail | _Head = _Head(max_stdout_bytes) if stdout_keep == "head" else _Tail(max_stdout_bytes)
    err = _Tail(max_stderr_bytes)
    assert proc.stdout is not None
    helpers: list[asyncio.Task[Any]] = [asyncio.create_task(_pump(proc.stdout, out))]
    if not merge_stderr:
        assert proc.stderr is not None
        helpers.append(asyncio.create_task(_pump(proc.stderr, err)))
    if stdin is not None:
        helpers.append(asyncio.create_task(_feed_stdin(proc, stdin)))
    waiter = asyncio.create_task(_wait_exit(proc))
    cancel_wait = asyncio.create_task(cancellation.wait())
    watchers: set[asyncio.Task[Any]] = {waiter, cancel_wait}
    overflow_wait: asyncio.Task[Any] | None = None
    if isinstance(out, _Head):
        overflow_wait = asyncio.create_task(out.overflowed.wait())
        watchers.add(overflow_wait)
    timed_out = cancelled = False
    kill_confirmed = True
    try:
        done, _ = await asyncio.wait(watchers, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if cancel_wait in done:
            cancelled = True
        if waiter in done and not cancelled:
            _reap_strays(proc, job)
        else:
            timed_out = not done
            await _kill_tree(proc, job)
            try:
                await asyncio.wait_for(asyncio.shield(waiter), _KILL_WAIT_S)
            except TimeoutError:  # pragma: no cover - needs an unkillable child
                kill_confirmed = False
        # Output may still be buffered in the pipes; an orphan holding a pipe open must not hang us.
        drains = [t for t in helpers if not t.done()]
        if drains:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(asyncio.gather(*drains, return_exceptions=True)), _DRAIN_GRACE_S)
    except asyncio.CancelledError:
        await _kill_tree(proc, job)
        raise
    finally:
        pending = [t for t in (*helpers, *watchers) if not t.done()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if job is not None:
            job.close()
    if cancelled or cancellation.cancelled:
        raise DelegateError(ErrorCode.CANCELLED, cancellation.reason or "cancelled")
    return ProcessRun(
        exit_code=proc.returncode,
        duration_ms=(clock.monotonic() - start) * 1000,
        stdout=bytes(out.buf),
        stdout_total_bytes=out.total,
        stderr_tail=bytes(err.buf),
        stderr_total_bytes=err.total,
        stdout_overflow=isinstance(out, _Head) and out.overflow,
        timed_out=timed_out,
        kill_confirmed=kill_confirmed,
    )
