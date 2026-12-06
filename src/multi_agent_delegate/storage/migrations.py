"""Versioned, forward-only SQLite migrations.

Rules:
- Applied versions are recorded in ``schema_migrations``. A database with no such table is
  version 0 (fresh or foreign) and gets every migration.
- Each migration runs in its own ``BEGIN IMMEDIATE`` transaction together with its
  ``schema_migrations`` row, so a crash leaves the database at the previous version.
- Re-running is idempotent: already-applied versions are skipped (re-checked inside the write
  transaction, so two processes opening the same file concurrently do not double-apply).
- A database whose recorded version is newer than :data:`LATEST_VERSION` is refused with
  ``STORAGE_ERROR`` *before* anything is written (no WAL switch, no bootstrap table).
- Migrations are never edited once released; add a new version instead.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from multi_agent_delegate.contracts import DelegateError, ErrorCode


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]


BOOTSTRAP = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    " version INTEGER PRIMARY KEY,"
    " name TEXT NOT NULL,"
    " applied_at REAL NOT NULL)"
)

MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        1,
        "initial",
        (
            "CREATE TABLE jobs ("
            " job_id TEXT PRIMARY KEY,"
            " task_id TEXT NOT NULL,"
            " batch_id TEXT,"
            " task_type TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " provider_id TEXT,"
            " model_id TEXT,"
            " attempts INTEGER NOT NULL DEFAULT 0,"
            " error_code TEXT,"
            " created_at REAL NOT NULL,"
            " updated_at REAL NOT NULL)",
            "CREATE TABLE metrics ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " job_id TEXT NOT NULL,"
            " task_type TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " provider_id TEXT,"
            " model_id TEXT,"
            " queue_ms REAL,"
            " prefill_ms REAL,"
            " generation_ms REAL,"
            " total_ms REAL,"
            " input_tokens INTEGER,"
            " output_tokens INTEGER,"
            " tokens_per_s REAL,"
            " retries INTEGER NOT NULL DEFAULT 0,"
            " escalated INTEGER NOT NULL DEFAULT 0,"
            " cache_hit INTEGER NOT NULL DEFAULT 0,"
            " validation_failed INTEGER NOT NULL DEFAULT 0,"
            " peak_vram_bytes INTEGER,"
            " recorded_at REAL NOT NULL)",
            "CREATE INDEX metrics_recorded_at ON metrics(recorded_at)",
            "CREATE TABLE cache_entries ("
            " key_digest TEXT PRIMARY KEY,"
            " provider_id TEXT,"
            " model_id TEXT,"
            " created_at REAL NOT NULL,"
            " byte_size INTEGER NOT NULL,"
            " content TEXT)",
        ),
    ),
    Migration(
        2,
        "recovery_and_lru",
        (
            "ALTER TABLE jobs ADD COLUMN interrupted INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE jobs ADD COLUMN run_id TEXT",
            "CREATE INDEX jobs_status ON jobs(status)",
            "ALTER TABLE cache_entries ADD COLUMN last_accessed_at REAL",
            "UPDATE cache_entries SET last_accessed_at = created_at",
            "CREATE INDEX cache_lru ON cache_entries(last_accessed_at)",
        ),
    ),
    Migration(
        3,
        "agent_workers_and_savings",
        (
            # Idempotency, sessions and compact terminal results (async polling, dedupe).
            "ALTER TABLE jobs ADD COLUMN idempotency_key TEXT",
            "ALTER TABLE jobs ADD COLUMN session_id TEXT",
            "ALTER TABLE jobs ADD COLUMN result_json TEXT",
            "CREATE UNIQUE INDEX jobs_idempotency ON jobs(idempotency_key) WHERE idempotency_key IS NOT NULL",
            # Cross-process admission slots for shared remote accounts.
            "CREATE TABLE provider_leases ("
            " lease_id TEXT PRIMARY KEY,"
            " pool TEXT NOT NULL,"
            " run_id TEXT NOT NULL,"
            " pid INTEGER NOT NULL,"
            " acquired_at REAL NOT NULL,"
            " expires_at REAL NOT NULL)",
            "CREATE INDEX provider_leases_pool ON provider_leases(pool)",
            # Last observed quota per provider (numeric metadata only).
            "CREATE TABLE quota_state ("
            " provider_id TEXT PRIMARY KEY,"
            " observation_json TEXT NOT NULL,"
            " observed_at REAL NOT NULL)",
            # One row per worker run (local or remote); the token-savings ledger.
            "CREATE TABLE usage_observations ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " run_id TEXT NOT NULL,"
            " attempt_id TEXT NOT NULL,"
            " source_event TEXT NOT NULL,"
            " session_id TEXT,"
            " logical_task_id TEXT NOT NULL,"
            " parent_id TEXT,"
            " worker_kind TEXT NOT NULL,"
            " provider_id TEXT,"
            " requested_model TEXT,"
            " actual_model TEXT,"
            " task_type TEXT NOT NULL,"
            " status TEXT NOT NULL,"
            " accepted INTEGER NOT NULL,"
            " validation_passed INTEGER,"
            " attempts INTEGER NOT NULL,"
            " cache_hit INTEGER NOT NULL,"
            " input_tokens INTEGER,"
            " output_tokens INTEGER,"
            " cached_tokens INTEGER,"
            " thinking_tokens INTEGER,"
            " total_tokens INTEGER,"
            " usage_source TEXT NOT NULL,"
            " result_bytes INTEGER,"
            " context_tokens INTEGER,"
            " claude_overhead_tokens INTEGER,"
            " overhead_source TEXT NOT NULL,"
            " baseline_task_id TEXT,"
            " recorded_at REAL NOT NULL,"
            " UNIQUE(run_id, attempt_id, source_event))",
            "CREATE INDEX usage_obs_time ON usage_observations(recorded_at)",
            "CREATE INDEX usage_obs_session ON usage_observations(session_id, recorded_at)",
            # Opt-in, owner-approved direct-Claude calibration (never collected automatically).
            "CREATE TABLE savings_baselines ("
            " version TEXT NOT NULL,"
            " task_type TEXT NOT NULL,"
            " size_bucket TEXT NOT NULL,"
            " direct_claude_tokens REAL NOT NULL,"
            " sample_count INTEGER NOT NULL,"
            " stdev_tokens REAL,"
            " method TEXT NOT NULL,"
            " created_at REAL NOT NULL,"
            " PRIMARY KEY(version, task_type, size_bucket))",
            # Oversized outputs kept by reference (content = model output; TTL purged).
            "CREATE TABLE artifacts ("
            " artifact_id TEXT PRIMARY KEY,"
            " job_id TEXT,"
            " kind TEXT NOT NULL,"
            " sha256 TEXT NOT NULL,"
            " byte_size INTEGER NOT NULL,"
            " content TEXT NOT NULL,"
            " created_at REAL NOT NULL,"
            " expires_at REAL NOT NULL)",
            "CREATE INDEX artifacts_expiry ON artifacts(expires_at)",
        ),
    ),
    Migration(
        4,
        "copilot_ai_credits",
        (
            "ALTER TABLE usage_observations ADD COLUMN ai_credits REAL",
            "ALTER TABLE usage_observations ADD COLUMN ai_credits_source TEXT NOT NULL DEFAULT 'none'",
        ),
    ),
)

LATEST_VERSION: int = MIGRATIONS[-1].version


def current_version(conn: sqlite3.Connection) -> int:
    """Highest applied version; 0 when ``schema_migrations`` does not exist. Read-only."""
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'").fetchone()
    if row is None:
        return 0
    (v,) = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(v)


def check_supported(conn: sqlite3.Connection) -> int:
    """Raise STORAGE_ERROR if the file was written by a newer build. Performs no writes."""
    v = current_version(conn)
    if v > LATEST_VERSION:
        raise DelegateError(
            ErrorCode.STORAGE_ERROR,
            f"database schema version {v} is newer than supported version {LATEST_VERSION}; refusing to open",
        )
    return v


def migrate(conn: sqlite3.Connection, now: float, migrations: tuple[Migration, ...] = MIGRATIONS) -> list[int]:
    """Apply pending migrations; returns the versions applied. ``conn`` must be in autocommit
    mode (``isolation_level=None``) so transactions here are explicit."""
    check_supported(conn)
    conn.execute(BOOTSTRAP)
    applied: list[int] = []
    for m in migrations:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if current_version(conn) >= m.version:
                conn.execute("ROLLBACK")
                continue
            for stmt in m.statements:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                (m.version, m.name, now),
            )
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        applied.append(m.version)
    return applied
