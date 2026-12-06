"""Copilot AI credits persistence, migration, and savings reporting."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import Status, StorageSpec, TaskType
from multi_agent_delegate.contracts.models import SavingsQuery, TokenCountSource, UsageObservation
from multi_agent_delegate.storage import SqliteStore, migrations


class _FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self._now = now

    def now(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._now


def _obs(**over: object) -> UsageObservation:
    base: dict[str, object] = {
        "run_id": "r1",
        "logical_task_id": "t1",
        "worker_kind": "copilot",
        "task_type": TaskType.SUMMARIZE,
        "status": Status.SUCCEEDED,
        "accepted": True,
        "recorded_at": 1_000.0,
    }
    base.update(over)
    return UsageObservation(**base)


def test_worker_kinds_reported_separately_and_filtered(tmp_path: Path) -> None:
    async def run() -> None:
        async with await SqliteStore.open(tmp_path / "db.sqlite", StorageSpec(), _FakeClock()) as store:
            assert await store.record_usage(
                _obs(
                    run_id="r1",
                    logical_task_id="t1",
                    worker_kind="local",
                    input_tokens=10,
                    output_tokens=5,
                    total_tokens=15,
                    usage_source=TokenCountSource.PROVIDER,
                )
            )
            assert await store.record_usage(
                _obs(
                    run_id="r2",
                    logical_task_id="t2",
                    worker_kind="agy",
                    input_tokens=20,
                    output_tokens=10,
                    total_tokens=30,
                    usage_source=TokenCountSource.PROVIDER,
                )
            )
            assert await store.record_usage(
                _obs(
                    run_id="r3",
                    logical_task_id="t3",
                    worker_kind="copilot",
                    ai_credits=0.4,
                    ai_credits_source="provider",
                )
            )

            all_rep = await store.token_savings(SavingsQuery(), scope="lifetime", worker_kind_label="all")
            assert [w.key for w in all_rep.by_worker] == ["agy", "copilot", "local"]
            by_kind = {w.key: w for w in all_rep.by_worker}
            assert by_kind["local"].ai_credits is None
            assert by_kind["local"].ai_credits_known_rows == 0
            assert by_kind["agy"].ai_credits is None
            assert by_kind["agy"].ai_credits_known_rows == 0
            assert by_kind["copilot"].ai_credits == pytest.approx(0.4)
            assert by_kind["copilot"].ai_credits_known_rows == 1

            cop_rep = await store.token_savings(
                SavingsQuery(worker_kinds=("copilot",)), scope="lifetime", worker_kind_label="copilot"
            )
            assert [w.key for w in cop_rep.by_worker] == ["copilot"]
            assert cop_rep.totals.runs == 1
            assert cop_rep.totals.ai_credits == pytest.approx(0.4)
            assert cop_rep.totals.ai_credits_known_rows == 1

            non_cop = await store.token_savings(
                SavingsQuery(worker_kinds=("local", "agy")), scope="lifetime", worker_kind_label="local,agy"
            )
            assert [w.key for w in non_cop.by_worker] == ["agy", "local"]
            assert non_cop.totals.ai_credits is None
            assert non_cop.totals.ai_credits_known_rows == 0

    asyncio.run(run())


def test_credits_summed_only_for_known_rows_and_null_when_none_known(tmp_path: Path) -> None:
    async def run() -> None:
        async with await SqliteStore.open(tmp_path / "db.sqlite", StorageSpec(), _FakeClock()) as store:
            await store.record_usage(
                _obs(run_id="r1", logical_task_id="t1", ai_credits=0.25, ai_credits_source="provider")
            )
            await store.record_usage(
                _obs(run_id="r2", logical_task_id="t2", ai_credits=0.75, ai_credits_source="estimated")
            )
            await store.record_usage(_obs(run_id="r3", logical_task_id="t3", ai_credits=None, ai_credits_source="none"))
            await store.record_usage(
                _obs(run_id="r4", logical_task_id="t4", worker_kind="local", ai_credits=None, ai_credits_source="none")
            )

            rep = await store.token_savings(SavingsQuery(), scope="lifetime", worker_kind_label="all")
            by_kind = {w.key: w for w in rep.by_worker}
            assert by_kind["copilot"].runs == 3
            assert by_kind["copilot"].ai_credits == pytest.approx(1.0)
            assert by_kind["copilot"].ai_credits_known_rows == 2
            assert by_kind["local"].ai_credits is None
            assert by_kind["local"].ai_credits_known_rows == 0
            assert rep.totals.ai_credits == pytest.approx(1.0)
            assert rep.totals.ai_credits_known_rows == 2

    asyncio.run(run())


def test_duplicate_observation_counted_once(tmp_path: Path) -> None:
    async def run() -> None:
        async with await SqliteStore.open(tmp_path / "db.sqlite", StorageSpec(), _FakeClock()) as store:
            obs = _obs(
                run_id="dup-1", attempt_id="final", source_event="service", ai_credits=0.5, ai_credits_source="provider"
            )
            assert await store.record_usage(obs) is True
            assert await store.record_usage(obs) is False

            rep = await store.token_savings(SavingsQuery(), scope="lifetime", worker_kind_label="all")
            assert rep.totals.runs == 1
            assert rep.totals.ai_credits == pytest.approx(0.5)
            assert rep.totals.ai_credits_known_rows == 1

    asyncio.run(run())


def test_migration_idempotent_and_upgrades_from_v3(tmp_path: Path) -> None:
    db_path = tmp_path / "upgrade.sqlite"
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        applied_v3 = migrations.migrate(conn, 100.0, migrations=migrations.MIGRATIONS[:-1])
        assert applied_v3 == [1, 2, 3]
        assert migrations.current_version(conn) == 3

        applied_v4 = migrations.migrate(conn, 200.0)
        assert applied_v4 == [4]
        assert migrations.current_version(conn) == 4

        applied_again = migrations.migrate(conn, 300.0)
        assert applied_again == []
        assert migrations.current_version(conn) == 4

        cols = {r[1]: r for r in conn.execute("PRAGMA table_info(usage_observations)").fetchall()}
        assert "ai_credits" in cols
        assert "ai_credits_source" in cols
        assert cols["ai_credits_source"][4] == "'none'"
    finally:
        conn.close()

    async def run() -> None:
        async with await SqliteStore.open(db_path, StorageSpec(), _FakeClock()) as store:
            assert await store.record_usage(
                _obs(run_id="r-up", logical_task_id="t-up", ai_credits=1.25, ai_credits_source="provider")
            )
            rep = await store.token_savings(SavingsQuery(), scope="lifetime", worker_kind_label="all")
            assert rep.totals.ai_credits == pytest.approx(1.25)
            assert rep.totals.ai_credits_known_rows == 1

    asyncio.run(run())


def test_report_with_zero_copilot_rows(tmp_path: Path) -> None:
    async def run() -> None:
        async with await SqliteStore.open(tmp_path / "db.sqlite", StorageSpec(), _FakeClock()) as store:
            await store.record_usage(_obs(run_id="r1", logical_task_id="t1", worker_kind="local"))
            rep_all = await store.token_savings(SavingsQuery(), scope="lifetime", worker_kind_label="all")
            assert rep_all.totals.runs == 1
            assert rep_all.totals.ai_credits is None
            assert rep_all.totals.ai_credits_known_rows == 0
