"""open_store resolves StorageSpec.path against the data dir."""

from __future__ import annotations

from pathlib import Path

from multi_agent_delegate.contracts import AppConfig, StorageSpec, Store
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.storage import open_store


async def test_relative_path_resolves_under_data_dir(tmp_path: Path, clock: FakeClock) -> None:
    cfg = AppConfig(storage=StorageSpec(path="nested/ld.sqlite"))
    store = await open_store(cfg, tmp_path / "data", clock)
    try:
        assert isinstance(store, Store)
        assert store.path == tmp_path / "data" / "nested" / "ld.sqlite"
        assert store.path.exists()
    finally:
        await store.close()


async def test_absolute_path_used_as_is_with_default_clock(tmp_path: Path) -> None:
    target = tmp_path / "abs" / "x.sqlite"
    store = await open_store(AppConfig(storage=StorageSpec(path=str(target))), tmp_path / "ignored")
    try:
        assert store.path == target
        assert target.exists()
        assert not (tmp_path / "ignored").exists()
    finally:
        await store.close()
