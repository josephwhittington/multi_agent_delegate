"""Concurrent coroutine writers and cross-connection lock contention (busy_timeout)."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import DelegateError, ErrorCode, MetricsQuery, Status

from .conftest import StoreFactory
from .helpers import make_job, make_sample


async def test_200_concurrent_writers_all_persisted(make_store: StoreFactory) -> None:
    store = await make_store()
    coros = []
    for i in range(200):
        if i % 2:
            coros.append(store.record_metrics(make_sample(f"j{i}", float(i), total_ms=float(i))))
        else:
            coros.append(store.record_job(make_job(f"j{i}", Status.SUCCEEDED, t=float(i))))
    results = await asyncio.gather(*coros, return_exceptions=True)
    assert [r for r in results if r is not None] == []
    assert (await store.query_metrics(MetricsQuery())).jobs == 100
    found = await asyncio.gather(*(store.get_job(f"j{i}") for i in range(0, 200, 2)))
    assert all(j is not None for j in found)


async def test_two_stores_same_file_concurrently(make_store: StoreFactory) -> None:
    a = await make_store()
    b = await make_store()
    await asyncio.gather(
        *(a.record_metrics(make_sample(f"a{i}", float(i))) for i in range(50)),
        *(b.record_metrics(make_sample(f"b{i}", float(i))) for i in range(50)),
    )
    assert (await a.query_metrics(MetricsQuery())).jobs == 100


def _lock_holder(db_path: Path) -> sqlite3.Connection:
    raw = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False, timeout=0)
    raw.execute("BEGIN IMMEDIATE")
    raw.execute("INSERT INTO cache_entries(key_digest, created_at, byte_size) VALUES ('lock', 0, 0)")
    return raw


async def test_short_contention_waits_and_succeeds(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store(busy_timeout_ms=5000)
    raw = _lock_holder(db_path)
    timer = threading.Timer(0.3, lambda: raw.execute("COMMIT"))
    timer.start()
    try:
        started = time.monotonic()
        await store.record_job(make_job("contended"))
        assert time.monotonic() - started >= 0.2  # it really waited for the lock
        assert await store.get_job("contended") is not None
    finally:
        timer.join()
        raw.close()


async def test_long_contention_fails_fast_with_storage_error(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store(busy_timeout_ms=200)
    raw = _lock_holder(db_path)
    try:
        started = time.monotonic()
        with pytest.raises(DelegateError) as ei:
            await store.record_metrics(make_sample("blocked", 1.0))
        elapsed = time.monotonic() - started
        assert ei.value.code is ErrorCode.STORAGE_ERROR
        assert ei.value.retryable is True
        assert "locked" in ei.value.safe_message
        assert elapsed < 5.0
    finally:
        raw.execute("ROLLBACK")
        raw.close()
    # The store is still usable after the failure (no half-open transaction left behind).
    await store.record_metrics(make_sample("after", 2.0))
    assert (await store.query_metrics(MetricsQuery())).jobs == 1


async def test_reads_not_blocked_by_writer(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store(busy_timeout_ms=100)
    await store.record_job(make_job("visible"))
    raw = _lock_holder(db_path)
    try:
        assert await store.get_job("visible") is not None  # WAL: readers proceed
    finally:
        raw.execute("ROLLBACK")
        raw.close()
