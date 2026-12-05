"""Builds the configured store for the service layer."""

from __future__ import annotations

from pathlib import Path

from multi_agent_delegate.contracts import AppConfig, Clock, SystemClock

from .sqlite_store import SqliteStore


def resolve_db_path(path: str, data_dir: Path) -> Path:
    """Absolute ``StorageSpec.path`` is used as is; a relative one resolves under ``data_dir``.
    ``~`` is expanded."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(data_dir) / p


async def open_store(config: AppConfig, data_dir: Path, clock: Clock | None = None) -> SqliteStore:
    """Open (creating and migrating if needed) the SQLite store described by ``config.storage``.

    Does *not* run restart recovery; the service should call ``recover_interrupted()`` once at
    startup.
    """
    spec = config.storage
    return await SqliteStore.open(resolve_db_path(spec.path, data_dir), spec, clock or SystemClock())
