"""S01-S09: token-savings ledger and report (real SQLite, synthetic observations, no model calls)."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from multi_agent_delegate.contracts import DelegateError, Status, TaskType, TokenCountSource
from multi_agent_delegate.contracts.models import SavingsBaseline, SavingsQuery, UsageObservation
from multi_agent_delegate.storage.savings import resolve_scope, size_bucket

from .conftest import StoreFactory

T0 = 1_750_000_000.0


def obs(run: str, task: str, *, kind: str = "local", accepted: bool = True, **kw: Any) -> UsageObservation:
    base: dict[str, Any] = {
        "run_id": run,
        "logical_task_id": task,
        "worker_kind": kind,
        "provider_id": "agy" if kind == "agy" else "ollama",
        "requested_model": "gemini-4-hydrogen-low" if kind == "agy" else "qwen3:4b",
        "task_type": TaskType.SUMMARIZE,
        "status": Status.SUCCEEDED if accepted else Status.FAILED,
        "accepted": accepted,
        "input_tokens": 1000,
        "output_tokens": 100,
        "usage_source": TokenCountSource.PROVIDER,
        "context_tokens": 1000,
        "claude_overhead_tokens": 500,
        "overhead_source": "caller",
        "recorded_at": T0,
        "session_id": "s1",
    }
    base.update(kw)
    return UsageObservation(**base)


def baseline(
    tokens: float, *, task_type: TaskType = TaskType.SUMMARIZE, bucket: str = "s", version: str = "v1"
) -> SavingsBaseline:
    return SavingsBaseline(
        version=version,
        task_type=task_type,
        size_bucket=bucket,  # type: ignore[arg-type]
        direct_claude_tokens=tokens,
        sample_count=5,
        method="paired benchmark",
        created_at=T0,
    )


async def report(store: Any, **q: Any) -> Any:
    label = q.pop("label", "all")
    return await store.token_savings(SavingsQuery(**q), scope="range", worker_kind_label=label)


async def test_S01_measured_usage_aggregates_and_workers_stay_distinct(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.record_usage(obs("r1", "t1"))
    await s.record_usage(
        obs("r2", "t2", input_tokens=None, output_tokens=None, usage_source=TokenCountSource.UNAVAILABLE)
    )
    await s.record_usage(obs("r3", "t3", accepted=False))
    await s.record_usage(obs("r4", "t4", attempts=2))
    await s.record_usage(obs("a1", "g1", kind="agy", input_tokens=12000, output_tokens=600, total_tokens=12600))
    r = await report(s)
    assert r.totals.attempted_tasks == 5
    assert r.totals.completed_tasks == 4
    assert r.totals.failed_tasks == 1
    assert r.totals.retry_count == 1
    assert r.totals.runs_with_missing_tokens == 1
    assert r.unknown_token_task_count == 1
    local, agy = {w.key: w for w in r.by_worker}["local"], {w.key: w for w in r.by_worker}["agy"]
    assert local.input_tokens == 3000  # missing counts stay out of sums, not zero-filled
    assert local.total_tokens == 3300
    assert agy.total_tokens == 12600
    assert local.wasted_runs == 1
    assert local.wasted_total_tokens == 1100
    only_local = await report(s, worker_kinds=("local",))
    assert only_local.totals.attempted_tasks == 4


async def test_S02_estimate_and_negative_savings(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.put_baselines([baseline(10_000)])
    await s.record_usage(obs("r1", "t1", claude_overhead_tokens=2500))
    r = await report(s)
    assert r.totals.estimated_direct_claude_tokens == 10_000
    assert r.totals.estimated_net_claude_tokens_saved == 7_500
    assert r.totals.estimated_savings_percent == 75.0
    assert r.baseline_version == "v1"
    s2 = await make_store(path=s.path.with_name("other.sqlite"))
    await s2.put_baselines([baseline(1_000)])
    await s2.record_usage(obs("r1", "t1", claude_overhead_tokens=2500))
    neg = await report(s2)
    assert neg.totals.estimated_net_claude_tokens_saved == -1_500  # preserved, not clamped to zero
    assert neg.totals.estimated_savings_percent == -150.0


async def test_S03_no_baseline_or_missing_overhead_is_null_or_partial(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.record_usage(obs("r1", "t1"))
    r = await report(s)
    assert r.totals.estimated_net_claude_tokens_saved is None
    assert r.totals.estimated_savings_percent is None
    assert r.totals.input_tokens == 1000  # worker counts still available
    assert any("baseline" in w for w in r.warnings)
    await s.put_baselines([baseline(10_000)])
    await s.record_usage(obs("r2", "t2", claude_overhead_tokens=None, overhead_source="none"))
    r2 = await report(s)
    assert r2.totals.comparable_tasks == 1  # t2 has no overhead data: excluded, not assumed zero
    assert r2.totals.estimate_coverage == 0.5
    assert r2.totals.overhead_is_partial


async def test_S04_no_double_counting(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.put_baselines([baseline(10_000)])
    assert await s.record_usage(obs("r1", "t1", claude_overhead_tokens=1000))
    assert not await s.record_usage(obs("r1", "t1", claude_overhead_tokens=1000))  # duplicate event ignored
    # A retry of the same logical task (failed first, then accepted) counts the task once.
    await s.record_usage(obs("r0", "t2", accepted=False, claude_overhead_tokens=300))
    await s.record_usage(obs("r2", "t2", claude_overhead_tokens=700))
    # Cache hit for the same logical task t1 adds no second acceptance.
    await s.record_usage(obs("r3", "t1", cache_hit=True, claude_overhead_tokens=0, input_tokens=0, output_tokens=0))
    # Batch children have their own logical ids; the parent id never adds a baseline.
    await s.record_usage(obs("c1", "batch:a", parent_id="batch", claude_overhead_tokens=1000))
    await s.record_usage(obs("c2", "batch:b", parent_id="batch", kind="agy", claude_overhead_tokens=1000))
    r = await report(s)
    assert r.totals.completed_tasks == 4
    assert r.totals.comparable_tasks == 4
    assert r.totals.cache_hits == 1
    assert r.totals.estimated_direct_claude_tokens == 40_000
    # 40k - (1000 + 0) - (300 + 700) - 1000 - 1000
    assert r.totals.estimated_net_claude_tokens_saved == 36_000
    per = {w.key: w for w in r.by_worker}
    assert per["local"].estimated_direct_claude_tokens == 30_000
    assert per["agy"].estimated_direct_claude_tokens == 10_000


async def test_S05_failed_cancelled_escalated_never_become_savings(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.put_baselines([baseline(10_000)])
    await s.record_usage(obs("r1", "t1", accepted=False, status=Status.CANCELLED, claude_overhead_tokens=400))
    await s.record_usage(obs("r2", "t2", accepted=False, status=Status.NEEDS_ESCALATION, claude_overhead_tokens=600))
    r = await report(s)
    assert r.totals.completed_tasks == 0
    assert r.totals.comparable_tasks == 0
    assert r.totals.estimated_net_claude_tokens_saved is None
    assert r.totals.wasted_runs == 2
    await s.record_usage(obs("r3", "t3", claude_overhead_tokens=1000))
    r2 = await report(s)
    assert r2.totals.estimated_net_claude_tokens_saved == 10_000 - 1000 - 400 - 600


async def test_S05_restart_replay_keeps_usage(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.record_usage(obs("r1", "t1"))
    path = s.path
    await s.close()
    s2 = await make_store(path=path)
    assert not await s2.record_usage(obs("r1", "t1"))  # replayed event after restart: ignored
    assert (await report(s2)).totals.runs == 1


async def test_S06_filters_session_time_model_and_pagination(make_store: StoreFactory) -> None:
    s = await make_store()
    for i in range(30):
        await s.record_usage(
            obs(
                f"r{i}",
                f"t{i}",
                recorded_at=T0 + i * 86400,
                session_id="s1" if i < 10 else "s2",
                requested_model=f"m{i % 3}",
            )
        )
    assert (await report(s, session_id="s1")).totals.attempted_tasks == 10
    assert (await report(s, start_at=T0, end_at=T0 + 5 * 86400)).totals.attempted_tasks == 5  # half-open
    assert (await report(s, model="m1")).totals.attempted_tasks == 10
    p1 = await report(s, breakdown_by="day", page_size=20, timezone="America/New_York")
    assert len(p1.breakdown) == 20
    assert p1.next_cursor == "20"
    p2 = await report(s, breakdown_by="day", page_size=20, offset=20, timezone="America/New_York")
    assert len(p2.breakdown) == 10
    assert p2.next_cursor is None
    keys = [b.key for b in p1.breakdown + p2.breakdown]
    assert keys == sorted(keys)
    assert len(set(keys)) == 30
    again = await report(s, breakdown_by="day", page_size=20, timezone="America/New_York")
    assert again == p1  # deterministic


def test_S06_calendar_scopes_respect_timezone_and_dst() -> None:
    tz = "America/New_York"
    zone = ZoneInfo(tz)
    # 2026-03-08 is the US spring-forward day; at 12:00 local, "today" starts at local midnight (EST, -5).
    now = datetime(2026, 3, 8, 12, 0, tzinfo=zone).timestamp()
    start, end = resolve_scope("today", now=now, tz=tz)
    assert end is None
    assert datetime.fromtimestamp(start, zone) == datetime(2026, 3, 8, 0, 0, tzinfo=zone)  # type: ignore[arg-type]
    start7, _ = resolve_scope("7d", now=now, tz=tz)
    assert datetime.fromtimestamp(start7, zone).date().isoformat() == "2026-03-02"  # type: ignore[arg-type]
    assert now - start7 == pytest.approx(6.5 * 86400 - 3600)  # one hour shorter across the DST jump
    assert resolve_scope("lifetime", now=now, tz=tz) == (None, None)
    with pytest.raises(DelegateError):
        resolve_scope("range", now=now, tz=tz, start_at=10, end_at=5)
    with pytest.raises(DelegateError):
        resolve_scope("range", now=now, tz=tz)


def test_size_buckets() -> None:
    assert [size_bucket(x) for x in (None, 100, 3999, 4000, 15999, 16000)] == ["s", "s", "s", "m", "m", "l"]


async def test_S07_report_works_offline_and_holds_no_content(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.record_usage(obs("r1", "C:\\Users\\me\\secret-task"))  # a path-like id is scrubbed on write
    r = await report(s, breakdown_by="task_type")
    dumped = r.model_dump_json()
    assert "Users" not in dumped
    assert "secret" not in dumped
    assert "Not billing data" in r.note


async def test_S08_concurrent_ingest_and_query(make_store: StoreFactory) -> None:
    import asyncio

    s = await make_store()

    async def writer(n: int) -> None:
        for i in range(50):
            await s.record_usage(obs(f"w{n}-{i}", f"t{n}-{i}"))

    async def reader() -> None:
        for _ in range(20):
            await report(s)

    await asyncio.gather(*(writer(n) for n in range(4)), reader())
    assert (await report(s)).totals.attempted_tasks == 200


@pytest.mark.slow
async def test_S09_100k_attempts_query_time_recorded(make_store: StoreFactory) -> None:
    s = await make_store()
    await s.put_baselines([baseline(8_000), baseline(20_000, bucket="m")])
    rows = [
        obs(
            f"r{i}",
            f"t{i // 2}",
            kind="agy" if i % 3 == 0 else "local",
            accepted=i % 7 != 0,
            context_tokens=(i % 3) * 6000,
            recorded_at=T0 + i,
            session_id=f"s{i % 50}",
        )
        for i in range(100_000)
    ]
    for chunk in range(0, len(rows), 5000):
        batch = rows[chunk : chunk + 5000]

        def tx(conn: Any, batch: list[UsageObservation] = batch) -> None:
            conn.executemany(
                "INSERT INTO usage_observations(run_id, attempt_id, source_event, session_id, logical_task_id,"
                " worker_kind, provider_id, requested_model, task_type, status, accepted, attempts, cache_hit,"
                " input_tokens, output_tokens, usage_source, context_tokens, claude_overhead_tokens,"
                " overhead_source, recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        o.run_id,
                        "final",
                        "service",
                        o.session_id,
                        o.logical_task_id,
                        o.worker_kind,
                        o.provider_id,
                        o.requested_model,
                        o.task_type.value,
                        o.status.value,
                        int(o.accepted),
                        1,
                        0,
                        o.input_tokens,
                        o.output_tokens,
                        "provider",
                        o.context_tokens,
                        o.claude_overhead_tokens,
                        "caller",
                        o.recorded_at,
                    )
                    for o in batch
                ],
            )

        await s._call(lambda tx=tx: s._write(tx), "bulk")  # type: ignore[misc]
    timings = []
    for _ in range(10):
        t = time.perf_counter()
        r = await report(s, breakdown_by="model")
        timings.append((time.perf_counter() - t) * 1000)
    timings.sort()
    p95 = timings[int(0.95 * (len(timings) - 1))]
    print(f"S09: 100k attempts, 50k logical tasks, p95 report = {p95:.1f} ms")
    assert r.totals.runs == 100_000
    assert r.totals.estimated_savings_percent is not None
    assert len(r.model_dump_json()) < 20_000  # bounded output
    session = await report(s, session_id="s7")
    assert session.totals.runs == 2000
