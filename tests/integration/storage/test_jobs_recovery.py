"""Job upsert and restart recovery (mark interrupted, never replay)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from multi_agent_delegate.contracts import Status
from multi_agent_delegate.storage import INTERRUPTED_ERROR_CODE

from .conftest import StoreFactory
from .helpers import make_job


async def test_record_job_upsert_keeps_created_at(make_store: StoreFactory) -> None:
    store = await make_store()
    await store.record_job(make_job("j1", Status.QUEUED, t=1.0))
    await store.record_job(make_job("j1", Status.SUCCEEDED, t=9.0, attempts=2))
    job = await store.get_job("j1")
    assert job is not None
    assert job.status is Status.SUCCEEDED
    assert job.attempts == 2
    assert job.created_at == 1.0
    assert job.updated_at == 9.0
    assert await store.get_job("missing") is None


async def test_restart_marks_non_terminal_interrupted(make_store: StoreFactory, db_path: Path) -> None:
    first = await make_store()
    await first.record_job(make_job("running", Status.RUNNING))
    await first.record_job(make_job("queued", Status.QUEUED))
    await first.record_job(make_job("validating", Status.VALIDATING))
    await first.record_job(make_job("done", Status.SUCCEEDED))
    await first.record_job(make_job("cancelled", Status.CANCELLED, error_code="CANCELLED"))
    await first.close()

    second = await make_store()
    await second.record_job(make_job("mine", Status.RUNNING))  # belongs to the live process
    recovered = await second.recover_interrupted()
    assert recovered == ["queued", "running", "validating"]

    for jid in recovered:
        job = await second.get_job(jid)
        assert job is not None
        assert job.status is Status.FAILED
        assert job.error_code == INTERRUPTED_ERROR_CODE
    done = await second.get_job("done")
    mine = await second.get_job("mine")
    assert done is not None
    assert done.status is Status.SUCCEEDED
    assert mine is not None
    assert mine.status is Status.RUNNING
    assert await second.interrupted_job_ids() == recovered
    # Idempotent and never replays: a second pass finds nothing, statuses stay terminal.
    assert await second.recover_interrupted() == []
    await second.close()
    with closing(sqlite3.connect(str(db_path))) as c:
        rows = dict(c.execute("SELECT job_id, interrupted FROM jobs").fetchall())
    assert rows == {"running": 1, "queued": 1, "validating": 1, "done": 0, "cancelled": 0, "mine": 0}


async def test_rerecording_clears_interrupted_flag(make_store: StoreFactory) -> None:
    first = await make_store()
    await first.record_job(make_job("j", Status.RUNNING))
    await first.close()
    second = await make_store()
    assert await second.recover_interrupted() == ["j"]
    await second.record_job(make_job("j", Status.FAILED, error_code="PROVIDER_ERROR"))
    assert await second.interrupted_job_ids() == []
