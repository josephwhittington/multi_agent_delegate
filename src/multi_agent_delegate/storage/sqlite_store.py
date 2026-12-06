"""SQLite implementation of ``contracts.Store`` (spec §8).

Concurrency model
-----------------
One ``sqlite3.Connection`` is owned by one dedicated worker thread (a single-worker
``ThreadPoolExecutor``). Every public coroutine submits a closure to that thread with
``loop.run_in_executor`` and awaits it, so:

- all statements are serialized in submission order -- many concurrent coroutine callers never
  contend with each other inside this process and never see ``database is locked``;
- the event loop is never blocked by disk I/O;
- the connection is only ever touched from the thread that created it (``check_same_thread``
  stays on).

Contention with *other* connections (another process, a backup tool) is handled by SQLite's
busy handler: ``PRAGMA busy_timeout = spec.busy_timeout_ms``. Writes start with
``BEGIN IMMEDIATE`` so the write lock is taken up front (in WAL mode a deferred read->write upgrade
can fail with SQLITE_BUSY without consulting the busy handler). If the lock is not obtained in
time the call fails with ``STORAGE_ERROR`` -- it never hangs indefinitely.

The connection is in autocommit mode (``isolation_level=None``); every multi-statement write is
an explicit transaction. Journal mode is WAL, ``foreign_keys=ON``, ``secure_delete=ON`` (purged
cache content is zeroed rather than left in free pages).

Data minimisation (T11)
-----------------------
Jobs and metrics hold only ids, enums, numbers and timestamps; every free-form string goes
through :mod:`multi_agent_delegate.storage.redaction`. The single exception is the cache ``content``
column, which holds the serialized ``TaskResult`` *only* when ``StorageSpec.store_content`` is
explicitly enabled -- that result may contain model output derived from workspace files.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import functools
import hashlib
import io
import json
import os
import sqlite3
import statistics
import sys
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from multi_agent_delegate.contracts import (
    CacheKey,
    Clock,
    DelegateError,
    ErrorCode,
    JobRecord,
    MetricSample,
    MetricsQuery,
    MetricsSummary,
    Status,
    StorageSpec,
    TaskResult,
    TaskType,
)
from multi_agent_delegate.contracts.models import (
    TERMINAL_STATUSES,
    QuotaObservation,
    SavingsBaseline,
    SavingsQuery,
    TokenSavingsReport,
    UsageObservation,
)

from . import migrations
from .redaction import scrub, scrub_error_code, scrub_opt
from .savings import build_report

T = TypeVar("T")

#: Error code stored for jobs found non-terminal at recovery (with ``interrupted = 1``).
INTERRUPTED_ERROR_CODE = ErrorCode.PROVIDER_ERROR.value

#: Values of ``CacheKey.model_digest`` that mean "model identity not resolved".
_UNRESOLVED_DIGESTS = frozenset({"", "unknown", "none", "null", "?", "n/a"})

METRIC_COLUMNS: tuple[str, ...] = (
    "job_id",
    "task_type",
    "status",
    "provider_id",
    "model_id",
    "queue_ms",
    "prefill_ms",
    "generation_ms",
    "total_ms",
    "input_tokens",
    "output_tokens",
    "tokens_per_s",
    "retries",
    "escalated",
    "cache_hit",
    "validation_failed",
    "peak_vram_bytes",
    "recorded_at",
)
_BOOL_METRICS = frozenset({"escalated", "cache_hit", "validation_failed"})

_TERMINAL_VALUES: tuple[str, ...] = tuple(sorted(s.value for s in TERMINAL_STATUSES))


def percentile(sorted_values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks, "inclusive" definition (same as
    ``statistics.quantiles(method="inclusive")``, NumPy's default and Excel ``PERCENTILE.INC``):
    rank = (n - 1) * q / 100. Empty input -> ``None``; one value -> that value."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    rank = (n - 1) * q / 100.0
    lo = int(rank)
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def is_unresolved_digest(digest: str) -> bool:
    return digest.strip().lower() in _UNRESOLVED_DIGESTS


def _storage_error(exc: BaseException, op: str) -> DelegateError:
    # sqlite messages carry no paths or payloads ("database is locked", "no such table: x").
    msg = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
    retryable = isinstance(exc, sqlite3.OperationalError) and "locked" in msg
    return DelegateError(ErrorCode.STORAGE_ERROR, f"{op} failed: {msg}", retryable=retryable)


class SqliteStore:
    """``contracts.Store`` backed by one SQLite file. Build with :meth:`open`."""

    def __init__(self, path: Path, spec: StorageSpec, clock: Clock) -> None:
        # Use ``open``; the constructor does no I/O.
        self.path = path
        self.spec = spec
        self.clock = clock
        self.run_id = uuid.uuid4().hex
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ld-sqlite")
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    # ------------------------------------------------------------------ lifecycle

    @classmethod
    async def open(cls, path: str | Path, spec: StorageSpec, clock: Clock) -> SqliteStore:
        store = cls(Path(path), spec, clock)
        try:
            await store._call(store._open_sync, "open", allow_unopened=True)
        except BaseException:
            store._executor.shutdown(wait=True)
            store._closed = True
            raise
        return store

    def _open_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.path),
            timeout=self.spec.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(self.spec.busy_timeout_ms)}")
            # Refuse newer schemas before *any* write (the WAL switch rewrites the header).
            migrations.check_supported(conn)
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise DelegateError(ErrorCode.STORAGE_ERROR, f"could not enable WAL (got {mode})")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA secure_delete = ON")
            migrations.migrate(conn, self.clock.now())
        except BaseException:
            conn.close()
            raise
        self._conn = conn

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._close_sync)
        self._executor.shutdown(wait=True)

    def _close_sync(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("PRAGMA optimize")
            self._conn.close()
            self._conn = None

    async def __aenter__(self) -> SqliteStore:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ plumbing

    async def _call(self, fn: Callable[[], T], op: str, *, allow_unopened: bool = False) -> T:
        if self._closed:
            raise DelegateError(ErrorCode.STORAGE_ERROR, f"{op} failed: store is closed")
        if not allow_unopened and self._conn is None:  # pragma: no cover - open() guarantees it
            raise DelegateError(ErrorCode.STORAGE_ERROR, f"{op} failed: store is not open")
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(self._executor, fn)
        except DelegateError:
            raise
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise _storage_error(exc, op) from None

    @property
    def _db(self) -> sqlite3.Connection:
        assert self._conn is not None
        return self._conn

    def _write(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run ``fn`` inside one ``BEGIN IMMEDIATE`` transaction (worker thread only)."""
        conn = self._db
        conn.execute("BEGIN IMMEDIATE")
        try:
            out = fn(conn)
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        return out

    # ------------------------------------------------------------------ cache

    def cache_allowed(self, key: CacheKey, result: TaskResult) -> bool:
        """Spec §8: never cache non-succeeded results or unresolved model identities (unless
        explicitly allowed)."""
        if result.status is not Status.SUCCEEDED:
            return False
        return not (is_unresolved_digest(key.model_digest) and not self.spec.allow_unresolved_model_cache)

    async def put_cache(self, key: CacheKey, result: TaskResult) -> None:
        """Record a cache entry. Silently refuses entries ``cache_allowed`` rejects. With
        ``store_content=False`` (default) only metadata is written: digest, timestamps, byte size,
        provider/model id."""
        if not self.cache_allowed(key, result):
            return
        payload = result.model_dump_json()
        size = len(payload.encode("utf-8"))
        content = payload if self.spec.store_content else None
        digest = key.digest()
        provider_id = scrub(key.provider_id)
        model_id = scrub(key.model_id)
        now = self.clock.now()
        max_entries = self.spec.cache_max_entries

        def tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO cache_entries(key_digest, provider_id, model_id, created_at, last_accessed_at,"
                " byte_size, content) VALUES (?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(key_digest) DO UPDATE SET provider_id=excluded.provider_id,"
                " model_id=excluded.model_id, created_at=excluded.created_at,"
                " last_accessed_at=excluded.last_accessed_at, byte_size=excluded.byte_size,"
                " content=excluded.content",
                (digest, provider_id, model_id, now, now, size, content),
            )
            self._evict(conn, max_entries)

        await self._call(lambda: self._write(tx), "put_cache")

    @staticmethod
    def _evict(conn: sqlite3.Connection, max_entries: int) -> None:
        (count,) = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
        excess = int(count) - max_entries
        if excess > 0:
            conn.execute(
                "DELETE FROM cache_entries WHERE key_digest IN ("
                " SELECT key_digest FROM cache_entries ORDER BY last_accessed_at ASC, created_at ASC, rowid ASC"
                " LIMIT ?)",
                (excess,),
            )

    async def get_cache(self, key: CacheKey) -> TaskResult | None:
        """Return the stored result on a fresh hit when content storage is enabled; otherwise
        ``None``. Expired entries (``cache_ttl_s``) are deleted on read. A hit refreshes the LRU
        timestamp. The result is returned exactly as stored; the caller marks ``cache_hit``."""
        if not self.spec.store_content:
            return None
        digest = key.digest()
        now = self.clock.now()
        ttl = self.spec.cache_ttl_s

        def tx(conn: sqlite3.Connection) -> str | None:
            row = conn.execute(
                "SELECT created_at, content FROM cache_entries WHERE key_digest = ?", (digest,)
            ).fetchone()
            if row is None:
                return None
            created_at, content = row
            if now - float(created_at) > ttl:
                conn.execute("DELETE FROM cache_entries WHERE key_digest = ?", (digest,))
                return None
            if content is None:
                return None
            conn.execute("UPDATE cache_entries SET last_accessed_at = ? WHERE key_digest = ?", (now, digest))
            return str(content)

        content = await self._call(lambda: self._write(tx), "get_cache")
        if content is None:
            return None
        try:
            return TaskResult.model_validate_json(content)
        except ValidationError:
            # Written by an incompatible schema: treat as a miss and drop it.
            await self._call(
                lambda: self._write(lambda c: c.execute("DELETE FROM cache_entries WHERE key_digest = ?", (digest,))),
                "get_cache",
            )
            return None

    async def purge_cache(self, older_than: float | None = None) -> int:
        """Delete cache entries. ``older_than`` is an age in seconds: entries created more than
        that long ago are removed; ``None`` removes everything. Returns rows deleted."""
        cutoff = None if older_than is None else self.clock.now() - older_than

        def tx(conn: sqlite3.Connection) -> int:
            if cutoff is None:
                cur = conn.execute("DELETE FROM cache_entries")
            else:
                cur = conn.execute("DELETE FROM cache_entries WHERE created_at < ?", (cutoff,))
            return int(cur.rowcount)

        return await self._call(lambda: self._write(tx), "purge_cache")

    async def cache_stats(self) -> dict[str, int]:
        """Entry count, entries with stored content, and total serialized bytes."""

        def q() -> dict[str, int]:
            n, with_content, size = self._db.execute(
                "SELECT COUNT(*), COUNT(content), COALESCE(SUM(byte_size), 0) FROM cache_entries"
            ).fetchone()
            return {"entries": int(n), "with_content": int(with_content), "bytes": int(size)}

        return await self._call(q, "cache_stats")

    # ------------------------------------------------------------------ jobs

    async def record_job(self, record: JobRecord) -> None:
        """Upsert by ``job_id``. ``created_at`` keeps its first value; everything else is last
        write wins. The row is tagged with this process's ``run_id`` for restart recovery."""
        params = (
            scrub(record.job_id),
            scrub(record.task_id),
            scrub_opt(record.batch_id),
            record.task_type.value,
            record.status.value,
            scrub_opt(record.provider_id),
            scrub_opt(record.model_id),
            int(record.attempts),
            scrub_error_code(record.error_code),
            float(record.created_at),
            float(record.updated_at),
            self.run_id,
            scrub_opt(record.idempotency_key),
            scrub_opt(record.session_id),
        )

        def tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO jobs(job_id, task_id, batch_id, task_type, status, provider_id, model_id,"
                " attempts, error_code, created_at, updated_at, run_id, interrupted, idempotency_key, session_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)"
                " ON CONFLICT(job_id) DO UPDATE SET task_id=excluded.task_id, batch_id=excluded.batch_id,"
                " task_type=excluded.task_type, status=excluded.status, provider_id=excluded.provider_id,"
                " model_id=excluded.model_id, attempts=excluded.attempts, error_code=excluded.error_code,"
                " updated_at=excluded.updated_at, run_id=excluded.run_id, interrupted=0,"
                " idempotency_key=COALESCE(jobs.idempotency_key, excluded.idempotency_key),"
                " session_id=COALESCE(jobs.session_id, excluded.session_id)",
                params,
            )

        await self._call(lambda: self._write(tx), "record_job")

    async def get_job(self, job_id: str) -> JobRecord | None:
        jid = scrub(job_id)

        def q() -> JobRecord | None:
            row = self._db.execute(
                "SELECT job_id, task_id, batch_id, task_type, status, provider_id, model_id, attempts,"
                " error_code, created_at, updated_at, idempotency_key, session_id FROM jobs WHERE job_id = ?",
                (jid,),
            ).fetchone()
            if row is None:
                return None
            return JobRecord(
                job_id=row[0],
                task_id=row[1],
                batch_id=row[2],
                task_type=TaskType(row[3]),
                status=Status(row[4]),
                provider_id=row[5],
                model_id=row[6],
                attempts=row[7],
                error_code=row[8],
                created_at=row[9],
                updated_at=row[10],
                idempotency_key=row[11],
                session_id=row[12],
            )

        return await self._call(q, "get_job")

    async def recover_interrupted(self) -> list[str]:
        """Mark every non-terminal job written by a *previous* store instance (different
        ``run_id``) as ``FAILED`` with ``error_code = PROVIDER_ERROR`` and ``interrupted = 1``.
        Jobs are never replayed. Returns the affected job ids (sorted).

        Assumes one live writer process per database file; call once at startup before
        accepting work."""
        now = self.clock.now()
        placeholders = ",".join("?" for _ in _TERMINAL_VALUES)

        def tx(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute(
                f"SELECT job_id FROM jobs WHERE status NOT IN ({placeholders})"  # noqa: S608 - placeholders only
                " AND (run_id IS NULL OR run_id != ?) ORDER BY job_id",
                (*_TERMINAL_VALUES, self.run_id),
            ).fetchall()
            ids = [str(r[0]) for r in rows]
            conn.executemany(
                "UPDATE jobs SET status = ?, error_code = ?, interrupted = 1, updated_at = ? WHERE job_id = ?",
                [(Status.FAILED.value, INTERRUPTED_ERROR_CODE, now, j) for j in ids],
            )
            return ids

        return await self._call(lambda: self._write(tx), "recover_interrupted")

    async def interrupted_job_ids(self) -> list[str]:
        def q() -> list[str]:
            rows = self._db.execute("SELECT job_id FROM jobs WHERE interrupted = 1 ORDER BY job_id").fetchall()
            return [str(r[0]) for r in rows]

        return await self._call(q, "interrupted_job_ids")

    # ------------------------------------------------------------------ metrics

    async def record_metrics(self, sample: MetricSample) -> None:
        row: dict[str, Any] = sample.model_dump(mode="python")
        row["job_id"] = scrub(sample.job_id)
        row["provider_id"] = scrub_opt(sample.provider_id)
        row["model_id"] = scrub_opt(sample.model_id)
        row["task_type"] = sample.task_type.value
        row["status"] = sample.status.value
        for b in _BOOL_METRICS:
            row[b] = int(bool(row[b]))
        values = tuple(row[c] for c in METRIC_COLUMNS)
        cols = ", ".join(METRIC_COLUMNS)
        marks = ", ".join("?" for _ in METRIC_COLUMNS)
        sql = f"INSERT INTO metrics({cols}) VALUES ({marks})"  # noqa: S608 - fixed column names

        await self._call(lambda: self._write(lambda c: c.execute(sql, values)), "record_metrics")

    def _select_samples(self, query: MetricsQuery) -> list[dict[str, Any]]:
        where: list[str] = []
        args: list[Any] = []
        if query.since is not None:
            where.append("recorded_at >= ?")
            args.append(query.since)
        if query.until is not None:
            where.append("recorded_at <= ?")
            args.append(query.until)
        if query.task_type is not None:
            where.append("task_type = ?")
            args.append(query.task_type.value)
        if query.model_id is not None:
            where.append("model_id = ?")
            args.append(scrub(query.model_id))
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        # Most recent ``limit`` samples, returned oldest-first.
        sql = (
            f"SELECT {', '.join(METRIC_COLUMNS)} FROM ("  # noqa: S608 - fixed columns, bound args
            f" SELECT *, id AS _id FROM metrics{clause} ORDER BY recorded_at DESC, id DESC LIMIT ?)"
            " ORDER BY recorded_at ASC, _id ASC"
        )
        args.append(query.limit)
        out: list[dict[str, Any]] = []
        for r in self._db.execute(sql, args).fetchall():
            d = dict(zip(METRIC_COLUMNS, r, strict=True))
            for b in _BOOL_METRICS:
                d[b] = bool(d[b])
            out.append(d)
        return out

    @staticmethod
    def summarize(rows: list[dict[str, Any]]) -> MetricsSummary:
        """Aggregate sample rows. Unknown values stay ``None`` (never 0): a sum or mean over a
        column is ``None`` when every sample's value is ``None``."""
        totals = sorted(float(r["total_ms"]) for r in rows if r["total_ms"] is not None)
        tps = [float(r["tokens_per_s"]) for r in rows if r["tokens_per_s"] is not None]
        ins = [int(r["input_tokens"]) for r in rows if r["input_tokens"] is not None]
        outs = [int(r["output_tokens"]) for r in rows if r["output_tokens"] is not None]
        return MetricsSummary(
            jobs=len(rows),
            succeeded=sum(r["status"] == Status.SUCCEEDED.value for r in rows),
            failed=sum(r["status"] == Status.FAILED.value for r in rows),
            escalated=sum(bool(r["escalated"]) for r in rows),
            validation_failures=sum(bool(r["validation_failed"]) for r in rows),
            cache_hits=sum(bool(r["cache_hit"]) for r in rows),
            retries=sum(int(r["retries"]) for r in rows),
            p50_total_ms=percentile(totals, 50),
            p95_total_ms=percentile(totals, 95),
            mean_tokens_per_s=statistics.fmean(tps) if tps else None,
            input_tokens=sum(ins) if ins else None,
            output_tokens=sum(outs) if outs else None,
            estimated_claude_tokens_avoided=None,
        )

    async def query_metrics(self, query: MetricsQuery) -> MetricsSummary:
        rows = await self._call(functools.partial(self._select_samples, query), "query_metrics")
        return self.summarize(rows)

    async def export_json(self, query: MetricsQuery) -> str:
        """JSON document ``{"schema": ..., "query": ..., "summary": ..., "samples": [...]}``.
        Samples contain only the persisted (already scrubbed) metric columns; unknown values are
        ``null``."""
        rows = await self._call(functools.partial(self._select_samples, query), "export_json")
        doc = {
            "schema": "multi_agent_delegate.metrics.v1",
            "query": query.model_dump(mode="json"),
            "summary": self.summarize(rows).model_dump(mode="json"),
            "samples": rows,
        }
        return json.dumps(doc, indent=2, sort_keys=False, allow_nan=False)

    async def export_csv(self, query: MetricsQuery) -> str:
        """CSV with a header row of :data:`METRIC_COLUMNS`. Unknown (``None``) values are empty
        cells -- never ``0``. Booleans are ``true``/``false``."""
        rows = await self._call(functools.partial(self._select_samples, query), "export_csv")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(METRIC_COLUMNS)
        for r in rows:
            w.writerow([_csv_cell(r[c]) for c in METRIC_COLUMNS])
        return buf.getvalue()

    # ------------------------------------------------------------------ idempotency / async results

    async def find_idempotent(self, key: str) -> tuple[str, Status, str | None] | None:
        """``(job_id, status, result_json)`` of the job submitted with ``key``, if any."""
        k = scrub(key)

        def q() -> tuple[str, Status, str | None] | None:
            row = self._db.execute(
                "SELECT job_id, status, result_json FROM jobs WHERE idempotency_key = ?", (k,)
            ).fetchone()
            return None if row is None else (str(row[0]), Status(row[1]), row[2])

        return await self._call(q, "find_idempotent")

    async def set_job_result(self, job_id: str, result_json: str) -> None:
        """Compact terminal result for async polling / idempotent replay (model output; nulled by
        :meth:`purge_artifacts` after ``artifact_ttl_s``)."""
        jid = scrub(job_id)

        def tx(conn: sqlite3.Connection) -> None:
            conn.execute("UPDATE jobs SET result_json = ? WHERE job_id = ?", (result_json, jid))

        await self._call(lambda: self._write(tx), "set_job_result")

    async def get_job_result(self, job_id: str) -> tuple[Status, str | None] | None:
        jid = scrub(job_id)

        def q() -> tuple[Status, str | None] | None:
            row = self._db.execute("SELECT status, result_json FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            return None if row is None else (Status(row[0]), row[1])

        return await self._call(q, "get_job_result")

    # ------------------------------------------------------------------ cross-process slots (SlotLeaser)

    async def acquire_slot(self, pool: str, capacity: int, ttl_s: float) -> str | None:
        """Transactional: reclaims leases that expired or whose holder process is gone, then grants
        one if fewer than ``capacity`` remain for ``pool``."""
        now = self.clock.now()
        pid = os.getpid()
        lease_id = uuid.uuid4().hex
        pool_s = scrub(pool)

        def tx(conn: sqlite3.Connection) -> str | None:
            rows = conn.execute(
                "SELECT lease_id, pid, run_id, expires_at FROM provider_leases WHERE pool = ?", (pool_s,)
            ).fetchall()
            stale = [r[0] for r in rows if r[3] <= now or (r[2] != self.run_id and not _pid_alive(int(r[1])))]
            conn.executemany("DELETE FROM provider_leases WHERE lease_id = ?", [(x,) for x in stale])
            if len(rows) - len(stale) >= capacity:
                return None
            conn.execute(
                "INSERT INTO provider_leases(lease_id, pool, run_id, pid, acquired_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (lease_id, pool_s, self.run_id, pid, now, now + ttl_s),
            )
            return lease_id

        return await self._call(lambda: self._write(tx), "acquire_slot")

    async def release_slot(self, lease_id: str) -> None:
        def tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM provider_leases WHERE lease_id = ?", (lease_id,))

        await self._call(lambda: self._write(tx), "release_slot")

    async def active_slots(self, pool: str) -> int:
        now = self.clock.now()
        pool_s = scrub(pool)

        def q() -> int:
            (n,) = self._db.execute(
                "SELECT COUNT(*) FROM provider_leases WHERE pool = ? AND expires_at > ?", (pool_s, now)
            ).fetchone()
            return int(n)

        return await self._call(q, "active_slots")

    async def get_quota_state(self, provider_id: str) -> QuotaObservation | None:
        pid = scrub(provider_id)

        def q() -> QuotaObservation | None:
            row = self._db.execute("SELECT observation_json FROM quota_state WHERE provider_id = ?", (pid,)).fetchone()
            if row is None:
                return None
            try:
                return QuotaObservation.model_validate_json(row[0])
            except ValidationError:
                return None

        return await self._call(q, "get_quota_state")

    async def put_quota_state(self, observation: QuotaObservation) -> None:
        pid = scrub(observation.provider_id)
        body = observation.model_dump_json()

        def tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO quota_state(provider_id, observation_json, observed_at) VALUES (?, ?, ?)"
                " ON CONFLICT(provider_id) DO UPDATE SET observation_json=excluded.observation_json,"
                " observed_at=excluded.observed_at",
                (pid, body, observation.observed_at),
            )

        await self._call(lambda: self._write(tx), "put_quota_state")

    # ------------------------------------------------------------------ token-savings ledger

    async def record_usage(self, obs: UsageObservation) -> bool:
        """Append one observation; returns False for a duplicate (same run/attempt/event)."""
        row = (
            scrub(obs.run_id),
            scrub(obs.attempt_id),
            scrub(obs.source_event),
            scrub_opt(obs.session_id),
            scrub(obs.logical_task_id),
            scrub_opt(obs.parent_id),
            obs.worker_kind,
            scrub_opt(obs.provider_id),
            scrub_opt(obs.requested_model),
            scrub_opt(obs.actual_model),
            obs.task_type.value,
            obs.status.value,
            int(obs.accepted),
            None if obs.validation_passed is None else int(obs.validation_passed),
            obs.attempts,
            int(obs.cache_hit),
            obs.input_tokens,
            obs.output_tokens,
            obs.cached_tokens,
            obs.thinking_tokens,
            obs.total_tokens,
            obs.usage_source.value,
            obs.ai_credits,
            obs.ai_credits_source,
            obs.result_bytes,
            obs.context_tokens,
            obs.claude_overhead_tokens,
            obs.overhead_source,
            scrub_opt(obs.baseline_task_id),
            obs.recorded_at,
        )
        sql = (
            "INSERT OR IGNORE INTO usage_observations(run_id, attempt_id, source_event, session_id,"  # noqa: S608
            " logical_task_id, parent_id, worker_kind, provider_id, requested_model, actual_model, task_type,"
            " status, accepted, validation_passed, attempts, cache_hit, input_tokens, output_tokens,"
            " cached_tokens, thinking_tokens, total_tokens, usage_source, ai_credits, ai_credits_source,"
            " result_bytes, context_tokens, claude_overhead_tokens, overhead_source, baseline_task_id,"
            " recorded_at)"
            " VALUES (" + ",".join("?" for _ in row) + ")"
        )

        def tx(conn: sqlite3.Connection) -> bool:
            return conn.execute(sql, row).rowcount == 1

        return await self._call(lambda: self._write(tx), "record_usage")

    async def put_baselines(self, baselines: list[SavingsBaseline]) -> int:
        rows = [
            (
                b.version,
                b.task_type.value,
                b.size_bucket,
                b.direct_claude_tokens,
                b.sample_count,
                b.stdev_tokens,
                b.method,
                b.created_at,
            )
            for b in baselines
        ]

        def tx(conn: sqlite3.Connection) -> int:
            conn.executemany(
                "INSERT OR REPLACE INTO savings_baselines(version, task_type, size_bucket, direct_claude_tokens,"
                " sample_count, stdev_tokens, method, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            return len(rows)

        return await self._call(lambda: self._write(tx), "put_baselines")

    async def token_savings(self, query: SavingsQuery, *, scope: str, worker_kind_label: str) -> TokenSavingsReport:
        def q() -> TokenSavingsReport:
            return build_report(self._db, query, scope=scope, worker_kind_label=worker_kind_label)

        return await self._call(q, "token_savings")

    async def purge_telemetry(self, older_than: float) -> int:
        """Delete ledger rows and metrics recorded before ``older_than`` (retention control)."""

        def tx(conn: sqlite3.Connection) -> int:
            n = conn.execute("DELETE FROM usage_observations WHERE recorded_at < ?", (older_than,)).rowcount
            n += conn.execute("DELETE FROM metrics WHERE recorded_at < ?", (older_than,)).rowcount
            return int(n)

        return await self._call(lambda: self._write(tx), "purge_telemetry")

    # ------------------------------------------------------------------ artifacts

    async def put_artifact(self, job_id: str | None, kind: str, content: str) -> str:
        """Store an oversized output by reference (expires after ``artifact_ttl_s``). Returns its id."""
        data = content.encode("utf-8")
        if len(data) > self.spec.artifact_max_bytes:
            raise DelegateError(ErrorCode.BAD_OUTPUT, "artifact exceeds storage.artifact_max_bytes", retryable=False)
        now = self.clock.now()
        aid = uuid.uuid4().hex
        digest = hashlib.sha256(data).hexdigest()
        row = (aid, scrub_opt(job_id), scrub(kind), digest, len(data), content, now, now + self.spec.artifact_ttl_s)

        def tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM artifacts WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT INTO artifacts(artifact_id, job_id, kind, sha256, byte_size, content, created_at,"
                " expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )

        await self._call(lambda: self._write(tx), "put_artifact")
        return aid

    async def get_artifact(self, artifact_id: str, offset: int = 0, max_chars: int = 6000) -> dict[str, Any] | None:
        now = self.clock.now()

        def q() -> dict[str, Any] | None:
            row = self._db.execute(
                "SELECT kind, sha256, byte_size, content, expires_at FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if row is None or row[4] <= now:
                return None
            text = str(row[3])
            start = max(0, offset)
            chunk = text[start : start + max(1, max_chars)]
            end = start + len(chunk)
            return {
                "artifact_id": artifact_id,
                "kind": row[0],
                "sha256": row[1],
                "byte_size": row[2],
                "total_chars": len(text),
                "offset": start,
                "content": chunk,
                "next_offset": end if end < len(text) else None,
            }

        return await self._call(q, "get_artifact")

    async def purge_artifacts(self) -> int:
        """Drop expired artifacts and stored job results older than ``artifact_ttl_s``."""
        now = self.clock.now()
        cutoff = now - self.spec.artifact_ttl_s

        def tx(conn: sqlite3.Connection) -> int:
            n = conn.execute("DELETE FROM artifacts WHERE expires_at <= ?", (now,)).rowcount
            conn.execute(
                "UPDATE jobs SET result_json = NULL WHERE result_json IS NOT NULL AND updated_at < ?", (cutoff,)
            )
            return int(n)

        return await self._call(lambda: self._write(tx), "purge_artifacts")


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness of a lease holder: False only when the process is surely gone."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return bool(ctypes.get_last_error() == 5)  # access denied: exists, owned by someone else
        try:
            code = ctypes.c_ulong()
            k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _csv_cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    s = str(v)
    # Neutralise spreadsheet formula injection in string cells (ids are free-form).
    if not isinstance(v, int | float) and s[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s
