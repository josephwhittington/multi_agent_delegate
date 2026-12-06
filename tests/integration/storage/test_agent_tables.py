"""Migration v3 tables: cross-process slots (T10), quota state, idempotency (T15), artifacts."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import JobRecord, Status, TaskType
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.contracts.models import QuotaBucket, QuotaObservation

from .conftest import StoreFactory


async def test_T10_slots_capped_across_two_store_instances(make_store: StoreFactory, db_path: Path) -> None:
    a = await make_store()
    b = await make_store(db_path)
    got = await asyncio.gather(*(s.acquire_slot("agy:agy", 2, 600) for s in (a, b, a, b, a)))
    granted = [x for x in got if x is not None]
    assert len(granted) == 2
    assert await a.active_slots("agy:agy") == 2
    await a.release_slot(granted[0])
    await a.release_slot(granted[0])  # idempotent: released exactly once
    assert await b.active_slots("agy:agy") == 1
    assert await b.acquire_slot("agy:agy", 2, 600) is not None
    assert await b.acquire_slot("agy:agy", 2, 600) is None


async def test_T10_expired_lease_reclaimed(make_store: StoreFactory, clock: FakeClock) -> None:
    s = await make_store()
    assert await s.acquire_slot("p", 1, 60) is not None
    assert await s.acquire_slot("p", 1, 60) is None
    clock.advance(61)
    assert await s.acquire_slot("p", 1, 60) is not None


async def test_T10_dead_holder_from_other_instance_reclaimed(make_store: StoreFactory, db_path: Path) -> None:
    a = await make_store()
    lid = await a.acquire_slot("p", 1, 3600)
    assert lid is not None
    proc = subprocess.run(  # noqa: ASYNC221 - a short-lived child whose pid is then dead
        [sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, check=True
    )
    dead_pid = int(proc.stdout)
    # Pretend the lease belongs to a crashed server process from an earlier run.
    with closing(sqlite3.connect(db_path, isolation_level=None)) as raw:
        raw.execute("UPDATE provider_leases SET pid = ?, run_id = 'old-run' WHERE lease_id = ?", (dead_pid, lid))
    b = await make_store(db_path)
    assert await b.acquire_slot("p", 1, 3600) is not None


async def test_live_holder_from_other_instance_not_reclaimed(make_store: StoreFactory, db_path: Path) -> None:
    a = await make_store()
    assert await a.acquire_slot("p", 1, 3600) is not None
    b = await make_store(db_path)  # same (live) pid, different run_id
    assert await b.acquire_slot("p", 1, 3600) is None


async def test_quota_state_persists_across_restart(make_store: StoreFactory, db_path: Path) -> None:
    a = await make_store()
    obs = QuotaObservation(
        provider_id="agy",
        state="cooldown",
        observed_at=10.0,
        source="provider",
        buckets=(QuotaBucket(id="gemini-5h", window="5h", remaining_fraction=0.0, reset_at=99.0),),
        cooldown_until=99.0,
    )
    await a.put_quota_state(obs)
    await a.close()
    b = await make_store(db_path)
    assert await b.get_quota_state("agy") == obs
    assert await b.get_quota_state("other") is None


def _job(job_id: str, status: Status, key: str | None = None) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        task_id="t",
        task_type=TaskType.SUMMARIZE,
        status=status,
        created_at=1.0,
        updated_at=2.0,
        idempotency_key=key,
        session_id="sess",
    )


async def test_T15_idempotency_key_lookup_and_result(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.record_job(_job("j1", Status.RUNNING, "k1"))
    assert await s.find_idempotent("k1") == ("j1", Status.RUNNING, None)
    await s.record_job(_job("j1", Status.SUCCEEDED))  # later upsert without key keeps the key
    await s.set_job_result("j1", '{"status":"succeeded"}')
    assert await s.find_idempotent("k1") == ("j1", Status.SUCCEEDED, '{"status":"succeeded"}')
    assert await s.get_job_result("j1") == (Status.SUCCEEDED, '{"status":"succeeded"}')
    job = await s.get_job("j1")
    assert job is not None
    assert job.session_id == "sess"
    assert await s.find_idempotent("nope") is None


async def test_T15_restart_never_replays_and_keeps_terminal_state(make_store: StoreFactory, db_path: Path) -> None:
    a = await make_store()
    await a.record_job(_job("run", Status.RUNNING, "k-run"))
    await a.record_job(_job("done", Status.SUCCEEDED, "k-done"))
    await a.close()
    b = await make_store(db_path)
    assert await b.recover_interrupted() == ["run"]
    assert (await b.find_idempotent("k-run"))[1] is Status.FAILED  # type: ignore[index]
    assert (await b.find_idempotent("k-done"))[1] is Status.SUCCEEDED  # type: ignore[index]


async def test_artifacts_paged_hashed_and_expire(make_store: StoreFactory, clock: FakeClock) -> None:
    s = await make_store(artifact_ttl_s=100)
    body = "diff --git a/x b/x\n" + ("é" * 9000)
    aid = await s.put_artifact("j1", "patch", body)
    first = await s.get_artifact(aid, 0, 5000)
    assert first is not None
    assert first["total_chars"] == len(body)
    assert first["next_offset"] == 5000
    second = await s.get_artifact(aid, first["next_offset"], 5000)
    assert second is not None
    assert first["content"] + second["content"] == body
    assert second["next_offset"] is None
    await s.set_job_result("j1", "{}")
    clock.advance(101)
    assert await s.get_artifact(aid) is None
    assert await s.purge_artifacts() == 1


async def test_artifact_size_cap(make_store: StoreFactory) -> None:
    from multi_agent_delegate.contracts import DelegateError

    s = await make_store(artifact_max_bytes=1024)
    with pytest.raises(DelegateError) as ei:
        await s.put_artifact(None, "patch", "x" * 2000)
    assert ei.value.code.value == "BAD_OUTPUT"
