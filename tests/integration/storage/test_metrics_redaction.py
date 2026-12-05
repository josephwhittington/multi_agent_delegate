"""Metrics aggregation, exports and T11 data minimisation."""

from __future__ import annotations

import csv
import io
import json
import statistics
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import MetricsQuery, Status, TaskType
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.storage import SqliteStore

from .conftest import StoreFactory
from .helpers import make_job, make_key, make_result, make_sample

PROMPT_MARKER = "PROMPT-MARKER-7f3a9c51"
AWS_SECRET = "AKIAIOSFODNN7EXAMPLE"
GH_SECRET = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0" * 2
ABS_PATH = r"C:\Users\alice\projects\topsecret\main.py"
FORBIDDEN: tuple[bytes, ...] = (
    PROMPT_MARKER.encode(),
    AWS_SECRET.encode(),
    GH_SECRET.encode(),
    b"ghp_",
    b"AKIA",
    b"alice",
    b"C:\\Users",
    b"C:\\\\Users",  # JSON-escaped form
    b"topsecret",
)


def _assert_clean(blob: bytes, where: str) -> None:
    for needle in FORBIDDEN:
        assert needle not in blob, f"{needle!r} leaked into {where}"
        assert needle.decode().encode("utf-16-le") not in blob, f"{needle!r} (utf-16) leaked into {where}"


def _db_files(db_path: Path) -> list[Path]:
    return [p for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")) if p.exists()]


async def _realistic_workload(store: SqliteStore, clock: FakeClock) -> None:
    # A model "echoes" the prompt, a secret and a host path into its output; cache is metadata-only.
    leaky_output = f"{PROMPT_MARKER} {AWS_SECRET} {GH_SECRET} {ABS_PATH}"
    for i in range(20):
        jid = f"job-{i}"
        await store.record_job(make_job(jid, Status.RUNNING, t=clock.now()))
        await store.put_cache(make_key(context_hash=f"{i:064x}"), make_result(text=leaky_output, task_id=f"t{i}"))
        await store.record_metrics(
            make_sample(jid, clock.now(), total_ms=100.0 + i, input_tokens=None, output_tokens=None)
        )
        await store.record_job(make_job(jid, Status.SUCCEEDED, t=clock.now()))
        clock.advance(1)
    # Defence in depth: careless callers put sensitive strings into free-form fields.
    await store.record_job(
        make_job(
            "job-leaky",
            Status.FAILED,
            t=clock.now(),
            batch_id=GH_SECRET,
            model_id=ABS_PATH,
            provider_id=f"token={AWS_SECRET}",
            error_code=f"failed reading {ABS_PATH}",
        )
    )
    await store.record_metrics(
        make_sample(ABS_PATH, clock.now(), status=Status.FAILED, model_id=AWS_SECRET, provider_id=GH_SECRET)
    )
    await store.record_job(make_job(f"job-{GH_SECRET}", Status.FAILED, t=clock.now()))


async def test_T11_db_and_exports_contain_no_sensitive_data(
    make_store: StoreFactory, db_path: Path, clock: FakeClock
) -> None:
    store = await make_store()
    await _realistic_workload(store, clock)

    # While open: main file + WAL hold the data.
    for p in _db_files(db_path):
        _assert_clean(p.read_bytes(), p.name)

    q = MetricsQuery()
    exported_json = await store.export_json(q)
    exported_csv = await store.export_csv(q)
    _assert_clean(exported_json.encode(), "json export")
    _assert_clean(exported_csv.encode(), "csv export")
    await store.close()

    for p in _db_files(db_path):
        _assert_clean(p.read_bytes(), f"{p.name} after close")


async def test_T11_purged_opt_in_content_is_zeroed(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(), make_result(text=PROMPT_MARKER))
    assert PROMPT_MARKER.encode() in b"".join(p.read_bytes() for p in _db_files(db_path))  # documented exception
    await store.purge_cache()
    await store.close()  # checkpoint folds the WAL back; secure_delete zeroes freed pages
    _assert_clean(b"".join(p.read_bytes() for p in _db_files(db_path)), "db after purge")


async def test_T11_null_usage_stays_null(make_store: StoreFactory) -> None:
    store = await make_store()
    for i in range(3):
        await store.record_metrics(make_sample(f"j{i}", 10.0 + i))
    summary = await store.query_metrics(MetricsQuery())
    assert summary.jobs == 3
    assert summary.input_tokens is None
    assert summary.output_tokens is None
    assert summary.mean_tokens_per_s is None
    assert summary.p50_total_ms is None
    assert summary.p95_total_ms is None
    assert summary.estimated_claude_tokens_avoided is None

    doc = json.loads(await store.export_json(MetricsQuery()))
    assert doc["summary"]["input_tokens"] is None
    assert doc["summary"]["p95_total_ms"] is None
    assert all(s["input_tokens"] is None and s["peak_vram_bytes"] is None for s in doc["samples"])

    rows = list(csv.DictReader(io.StringIO(await store.export_csv(MetricsQuery()))))
    assert len(rows) == 3
    assert all(r["input_tokens"] == "" and r["tokens_per_s"] == "" for r in rows)
    assert all(r["retries"] == "0" and r["cache_hit"] == "false" for r in rows)


async def test_T11_partial_usage_sums_only_known(make_store: StoreFactory) -> None:
    store = await make_store()
    await store.record_metrics(make_sample("a", 1.0, input_tokens=10, output_tokens=None))
    await store.record_metrics(make_sample("b", 2.0, input_tokens=None, output_tokens=None))
    await store.record_metrics(make_sample("c", 3.0, input_tokens=5, output_tokens=None))
    s = await store.query_metrics(MetricsQuery())
    assert s.input_tokens == 15
    assert s.output_tokens is None


async def test_summary_aggregates_and_percentiles(make_store: StoreFactory) -> None:
    store = await make_store()
    totals = [float(x) for x in range(1, 21)]
    for i, t in enumerate(totals):
        await store.record_metrics(
            make_sample(
                f"j{i}",
                float(i),
                total_ms=t,
                tokens_per_s=10.0 * (i % 2 + 1),
                status=Status.SUCCEEDED if i % 4 else Status.FAILED,
                retries=1 if i % 5 == 0 else 0,
                escalated=i == 3,
                cache_hit=i % 10 == 0,
                validation_failed=i in (1, 2),
                input_tokens=1,
                output_tokens=2,
            )
        )
    s = await store.query_metrics(MetricsQuery())
    q = statistics.quantiles(totals, n=100, method="inclusive")
    assert s.jobs == 20
    assert s.failed == 5
    assert s.succeeded == 15
    assert s.escalated == 1
    assert s.validation_failures == 2
    assert s.cache_hits == 2
    assert s.retries == 4
    assert s.p50_total_ms == pytest.approx(q[49])
    assert s.p95_total_ms == pytest.approx(q[94])
    assert s.mean_tokens_per_s == pytest.approx(15.0)
    assert s.input_tokens == 20
    assert s.output_tokens == 40


async def test_query_filters_and_limit(make_store: StoreFactory) -> None:
    store = await make_store()
    for i in range(10):
        await store.record_metrics(
            make_sample(
                f"j{i}",
                float(i),
                total_ms=float(i),
                task_type=TaskType.SUMMARIZE if i < 5 else TaskType.REVIEW_CODE,
                model_id="m-a" if i % 2 else "m-b",
            )
        )
    assert (await store.query_metrics(MetricsQuery(since=3, until=6))).jobs == 4
    assert (await store.query_metrics(MetricsQuery(task_type=TaskType.REVIEW_CODE))).jobs == 5
    assert (await store.query_metrics(MetricsQuery(model_id="m-a"))).jobs == 5
    limited = json.loads(await store.export_json(MetricsQuery(limit=3)))
    assert [s["job_id"] for s in limited["samples"]] == ["j7", "j8", "j9"]  # most recent, oldest first


async def test_model_filter_matches_scrubbed_value(make_store: StoreFactory) -> None:
    store = await make_store()
    await store.record_metrics(make_sample("j", 1.0, model_id=ABS_PATH))
    assert (await store.query_metrics(MetricsQuery(model_id=ABS_PATH))).jobs == 1


async def test_csv_neutralises_formula_cells(make_store: StoreFactory) -> None:
    store = await make_store()
    await store.record_metrics(make_sample("=HYPERLINK(1)", 1.0))
    out = await store.export_csv(MetricsQuery())
    row = next(csv.DictReader(io.StringIO(out)))
    assert row["job_id"] == "'=HYPERLINK(1)"
