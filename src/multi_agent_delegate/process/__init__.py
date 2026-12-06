"""Shared subprocess supervision (validation profiles and agent CLIs). Depends only on contracts."""

from .runner import ProcessRun, resolve_executable, run_process, sanitized_env

__all__ = ["ProcessRun", "resolve_executable", "run_process", "sanitized_env"]
