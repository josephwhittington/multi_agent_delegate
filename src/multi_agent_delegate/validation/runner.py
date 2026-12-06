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

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from multi_agent_delegate.contracts import (
    CancellationToken,
    Clock,
    DelegateError,
    ErrorCode,
    SystemClock,
    ValidationCheck,
    ValidationProfileSpec,
)
from multi_agent_delegate.process.runner import resolve_executable, run_process, sanitized_env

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
_IS_WINDOWS = sys.platform == "win32"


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

    run = await run_process(
        (str(exe), *profile.argv[1:]),
        cwd=cwd,
        env=env,
        timeout_s=profile.timeout_s,
        cancellation=cancellation,
        max_stdout_bytes=profile.max_output_bytes,
        stdout_keep="tail",
        merge_stderr=True,
        clock=clock,
    )
    if run.start_error:
        return failed_start(run.start_error)
    return ProfileRun(
        profile=profile.name,
        exit_code=run.exit_code,
        duration_ms=(clock.monotonic() - start) * 1000,
        output_tail=run.stdout,
        output_total_bytes=run.stdout_total_bytes,
        timed_out=run.timed_out,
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
