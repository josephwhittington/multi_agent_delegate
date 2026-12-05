"""W5 private fixtures: real SQLite files under tmp_path, always closed before cleanup."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from multi_agent_delegate.contracts import StorageSpec
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.storage import SqliteStore

StoreFactory = Callable[..., Awaitable[SqliteStore]]


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "store.sqlite"


@pytest.fixture
async def make_store(db_path: Path, clock: FakeClock) -> AsyncIterator[StoreFactory]:
    opened: list[SqliteStore] = []

    async def _make(path: Path | None = None, clk: FakeClock | None = None, **spec: Any) -> SqliteStore:
        s = await SqliteStore.open(path or db_path, StorageSpec(**spec), clk or clock)
        opened.append(s)
        return s

    yield _make
    for s in opened:
        await s.close()
