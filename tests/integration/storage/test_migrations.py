"""Versioned migrations: fresh, idempotent re-open, upgrade from v0/v1, newer DB refused untouched."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import DelegateError, ErrorCode, StorageSpec, Store
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.storage import LATEST_VERSION, SqliteStore
from multi_agent_delegate.storage import migrations as mig

from .conftest import StoreFactory
from .helpers import make_job


def _raw(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(str(path), isolation_level=None)


def _versions(path: Path) -> list[int]:
    with closing(_raw(path)) as c:
        return [r[0] for r in c.execute("SELECT version FROM schema_migrations ORDER BY version")]


def _tables(path: Path) -> set[str]:
    with closing(_raw(path)) as c:
        return {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}


async def test_fresh_db_gets_all_migrations_and_wal(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store()
    assert isinstance(store, Store)
    await store.close()
    assert _versions(db_path) == [m.version for m in mig.MIGRATIONS]
    assert {"jobs", "metrics", "cache_entries", "schema_migrations"} <= _tables(db_path)
    with closing(_raw(db_path)) as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


async def test_reopen_is_idempotent(make_store: StoreFactory, db_path: Path, clock: FakeClock) -> None:
    s1 = await make_store()
    await s1.record_job(make_job("j1"))
    await s1.close()
    s2 = await make_store()
    assert (await s2.get_job("j1")) is not None
    await s2.close()
    assert _versions(db_path) == list(range(1, LATEST_VERSION + 1))
    with closing(_raw(db_path)) as c:
        assert mig.migrate(c, clock.now()) == []
        assert mig.current_version(c) == LATEST_VERSION


async def test_upgrade_from_v0_foreign_db_preserves_data(make_store: StoreFactory, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True)
    with closing(_raw(db_path)) as c:
        c.execute("CREATE TABLE notes(x TEXT)")
        c.execute("INSERT INTO notes VALUES ('keep me')")
    store = await make_store()
    await store.close()
    assert _versions(db_path) == list(range(1, LATEST_VERSION + 1))
    with closing(_raw(db_path)) as c:
        assert c.execute("SELECT x FROM notes").fetchone()[0] == "keep me"


async def test_upgrade_from_hand_built_v1(make_store: StoreFactory, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True)
    with closing(_raw(db_path)) as c:
        c.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at REAL)")
        c.execute(
            "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, batch_id TEXT, task_type TEXT NOT NULL,"
            " status TEXT NOT NULL, provider_id TEXT, model_id TEXT, attempts INTEGER NOT NULL DEFAULT 0,"
            " error_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)"
        )
        c.execute(
            "CREATE TABLE metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, task_type TEXT NOT NULL,"
            " status TEXT NOT NULL, provider_id TEXT, model_id TEXT, queue_ms REAL, prefill_ms REAL,"
            " generation_ms REAL, total_ms REAL, input_tokens INTEGER, output_tokens INTEGER, tokens_per_s REAL,"
            " retries INTEGER NOT NULL DEFAULT 0, escalated INTEGER NOT NULL DEFAULT 0,"
            " cache_hit INTEGER NOT NULL DEFAULT 0, validation_failed INTEGER NOT NULL DEFAULT 0,"
            " peak_vram_bytes INTEGER, recorded_at REAL NOT NULL)"
        )
        c.execute(
            "CREATE TABLE cache_entries (key_digest TEXT PRIMARY KEY, provider_id TEXT, model_id TEXT,"
            " created_at REAL NOT NULL, byte_size INTEGER NOT NULL, content TEXT)"
        )
        c.execute("INSERT INTO schema_migrations VALUES (1, 'initial', 0)")
        c.execute(
            "INSERT INTO jobs VALUES ('old-job', 'task', NULL, 'summarize', 'running', 'ollama', 'm', 0, NULL, 5, 5)"
        )
        c.execute("INSERT INTO cache_entries VALUES ('d1', 'ollama', 'm', 42.0, 10, NULL)")

    store = await make_store()
    job = await store.get_job("old-job")
    assert job is not None
    assert job.status.value == "running"
    # v2 recovery column works on pre-existing rows (run_id NULL => previous process).
    assert await store.recover_interrupted() == ["old-job"]
    await store.close()
    assert _versions(db_path) == list(range(1, LATEST_VERSION + 1))
    with closing(_raw(db_path)) as c:
        assert c.execute("SELECT last_accessed_at FROM cache_entries WHERE key_digest='d1'").fetchone()[0] == 42.0


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wal_exists(path: Path) -> bool:
    return Path(f"{path}-wal").exists()


def _write_garbage(path: Path) -> None:
    path.write_bytes(b"this is definitely not sqlite" * 100)


async def test_newer_version_refused_untouched(db_path: Path, clock: FakeClock) -> None:
    db_path.parent.mkdir(parents=True)
    with closing(_raw(db_path)) as c:
        c.execute(mig.BOOTSTRAP)
        c.execute("INSERT INTO schema_migrations VALUES (?, 'from-the-future', 0)", (LATEST_VERSION + 7,))
        c.execute("CREATE TABLE future_stuff(x)")
    before = _file_digest(db_path)
    with pytest.raises(DelegateError) as ei:
        await SqliteStore.open(db_path, StorageSpec(), clock)
    assert ei.value.code is ErrorCode.STORAGE_ERROR
    assert "newer" in ei.value.safe_message
    assert _file_digest(db_path) == before
    assert not _wal_exists(db_path)
    with closing(_raw(db_path)) as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


async def test_not_a_database_is_storage_error(db_path: Path, clock: FakeClock) -> None:
    db_path.parent.mkdir(parents=True)
    _write_garbage(db_path)
    with pytest.raises(DelegateError) as ei:
        await SqliteStore.open(db_path, StorageSpec(), clock)
    assert ei.value.code is ErrorCode.STORAGE_ERROR
    assert str(db_path) not in ei.value.safe_message


def test_failed_migration_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    bad = (
        *mig.MIGRATIONS,
        mig.Migration(99, "broken", ("CREATE TABLE half_done(x)", "THIS IS NOT SQL")),
    )
    with closing(_raw(path)) as c:
        with pytest.raises(sqlite3.Error):
            mig.migrate(c, 1.0, bad)
        assert mig.current_version(c) == LATEST_VERSION
        names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "half_done" not in names


async def test_closed_store_raises_storage_error(make_store: StoreFactory) -> None:
    store = await make_store()
    await store.close()
    await store.close()  # idempotent
    with pytest.raises(DelegateError) as ei:
        await store.record_job(make_job("x"))
    assert ei.value.code is ErrorCode.STORAGE_ERROR


async def test_async_context_manager_closes(db_path: Path, clock: FakeClock) -> None:
    async with await SqliteStore.open(db_path, StorageSpec(), clock) as store:
        await store.record_job(make_job("cm"))
    with pytest.raises(DelegateError):
        await store.get_job("cm")


async def test_non_wal_capable_target_refused(clock: FakeClock) -> None:
    with pytest.raises(DelegateError) as ei:
        await SqliteStore.open(Path(":memory:"), StorageSpec(), clock)
    assert ei.value.code is ErrorCode.STORAGE_ERROR
    assert "WAL" in ei.value.safe_message


async def test_failed_write_rolls_back_transaction(make_store: StoreFactory) -> None:
    store = await make_store()

    def bad(conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO cache_entries(key_digest, created_at, byte_size) VALUES ('x', 0, 0)")
        conn.execute("INSERT INTO cache_entries(key_digest, created_at, byte_size) VALUES ('x', 0, 0)")

    with pytest.raises(DelegateError) as ei:
        await store._call(lambda: store._write(bad), "test")
    assert ei.value.code is ErrorCode.STORAGE_ERROR
    assert ei.value.retryable is False
    assert (await store.cache_stats())["entries"] == 0
