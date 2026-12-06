"""Token-savings ledger aggregation (spec §8.1). Pure functions over one SQLite connection.

Method (all values are estimates and labelled as such):

- Worker usage is **measured** (provider-reported tokens), counted per run, with known / estimated /
  missing counts. A run without token counts is unknown, never zero. Runs that never led to an
  accepted result are reported again as *wasted* usage.
- Work is counted per **logical task** (``logical_task_id``), so retries, cache hits and repeated
  submissions of the same task never count accepted work twice.
- Savings are only estimated for accepted logical tasks whose task type and context-size bucket
  have an owner-approved direct-Claude baseline. ``net = baseline - attributed Claude overhead``
  (negative values are kept). Claude overhead of logical tasks that never succeeded is subtracted
  too, because that orchestration was spent for nothing. Worker tokens are never subtracted from
  Claude tokens (different models, tokenizers and context).
- Coverage = comparable accepted tasks / accepted tasks. Uncovered work is not extrapolated.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import SavingsQuery, TokenSavingsReport, WorkerTotals

Scope = Literal["session", "today", "7d", "30d", "lifetime", "range"]

#: Context-size buckets for baseline matching (estimated staged-context tokens).
BUCKET_LIMITS = (("s", 4_000), ("m", 16_000))


def size_bucket(context_tokens: int | None) -> str:
    if context_tokens is None:
        return "s"
    for name, limit in BUCKET_LIMITS:
        if context_tokens < limit:
            return name
    return "l"


def resolve_scope(
    scope: Scope,
    *,
    now: float,
    tz: str,
    start_at: float | None = None,
    end_at: float | None = None,
) -> tuple[float | None, float | None]:
    """Half-open ``[start, end)`` in UTC epoch seconds. Calendar scopes use local midnight in ``tz``
    (DST-correct: midnight is computed in local time, then converted)."""
    zone = ZoneInfo(tz)
    local_now = datetime.fromtimestamp(now, zone)
    midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)

    def local_midnight_days_ago(days: int) -> float:
        d = (midnight - timedelta(days=days)).replace(tzinfo=None)
        return d.replace(tzinfo=zone).timestamp()

    if scope in ("session", "lifetime"):
        return None, None
    if scope == "today":
        return local_midnight_days_ago(0), None
    if scope == "7d":
        return local_midnight_days_ago(6), None
    if scope == "30d":
        return local_midnight_days_ago(29), None
    if start_at is None or end_at is None:
        raise DelegateError(ErrorCode.INVALID_INPUT, "scope 'range' needs start_at and end_at")
    if end_at <= start_at:
        raise DelegateError(ErrorCode.INVALID_INPUT, "end_at must be after start_at")
    if end_at - start_at > 3660 * 24 * 3600:
        raise DelegateError(ErrorCode.INVALID_INPUT, "range is limited to ten years")
    return start_at, end_at


_GROUP_SQL = """
SELECT
  worker_kind,
  logical_task_id,
  MAX(accepted)                                        AS accepted,
  COUNT(*)                                             AS runs,
  SUM(CASE WHEN attempts > 1 THEN attempts - 1 ELSE 0 END) AS retries,
  SUM(cache_hit)                                       AS cache_hits,
  SUM(input_tokens)                                    AS input_tokens,
  SUM(output_tokens)                                   AS output_tokens,
  SUM(COALESCE(total_tokens, input_tokens + output_tokens)) AS total_tokens,
  SUM(CASE WHEN usage_source = 'provider' AND COALESCE(total_tokens, input_tokens + output_tokens) IS NOT NULL
      THEN 1 ELSE 0 END)                               AS known_runs,
  SUM(CASE WHEN usage_source = 'estimated' THEN 1 ELSE 0 END) AS estimated_runs,
  SUM(CASE WHEN COALESCE(total_tokens, input_tokens + output_tokens) IS NULL THEN 1 ELSE 0 END) AS missing_runs,
  SUM(ai_credits)                                      AS ai_credits,
  SUM(CASE WHEN ai_credits IS NOT NULL THEN 1 ELSE 0 END) AS ai_credits_known_rows,
  SUM(CASE WHEN accepted = 0 THEN 1 ELSE 0 END)        AS wasted_runs,
  SUM(CASE WHEN accepted = 0 THEN COALESCE(total_tokens, input_tokens + output_tokens) END) AS wasted_tokens,
  SUM(CASE WHEN overhead_source = 'caller' THEN claude_overhead_tokens END)    AS overhead_observed,
  SUM(CASE WHEN overhead_source = 'estimated' THEN claude_overhead_tokens END) AS overhead_estimated,
  SUM(CASE WHEN overhead_source = 'none' OR claude_overhead_tokens IS NULL THEN 1 ELSE 0 END) AS overhead_missing,
  MAX(task_type)                                       AS task_type,
  MAX(context_tokens)                                  AS context_tokens,
  MAX(provider_id)                                     AS provider_id,
  MAX(requested_model)                                 AS model,
  MIN(recorded_at)                                     AS first_at
FROM usage_observations
WHERE {where}
GROUP BY worker_kind, logical_task_id
"""


def _where(q: SavingsQuery) -> tuple[str, list[Any]]:
    clauses: list[str] = ["1 = 1"]
    args: list[Any] = []
    if q.start_at is not None:
        clauses.append("recorded_at >= ?")
        args.append(q.start_at)
    if q.end_at is not None:
        clauses.append("recorded_at < ?")
        args.append(q.end_at)
    if q.session_id is not None:
        clauses.append("session_id = ?")
        args.append(q.session_id)
    if q.worker_kinds is not None:
        clauses.append(f"worker_kind IN ({','.join('?' for _ in q.worker_kinds)})")
        args.extend(q.worker_kinds)
    if q.model is not None:
        clauses.append("requested_model = ?")
        args.append(q.model)
    return " AND ".join(clauses), args


_ROLLUP_SQL = """
SELECT {key} AS k,
  COUNT(*)                                      AS attempted,
  SUM(t.accepted)                               AS completed,
  SUM(1 - t.accepted)                           AS failed,
  SUM(t.retries + t.runs - 1)                   AS retries,
  SUM(t.cache_hits)                             AS cache_hits,
  SUM(t.runs)                                   AS runs,
  SUM(t.input_tokens)                           AS input_tokens,
  SUM(t.output_tokens)                          AS output_tokens,
  SUM(t.total_tokens)                           AS total_tokens,
  SUM(t.known_runs)                             AS known_runs,
  SUM(t.estimated_runs)                         AS estimated_runs,
  SUM(t.missing_runs)                           AS missing_runs,
  SUM(t.ai_credits)                             AS ai_credits,
  SUM(t.ai_credits_known_rows)                  AS ai_credits_known_rows,
  SUM(CASE WHEN t.missing_runs = t.runs THEN 1 ELSE 0 END) AS unknown_tasks,
  SUM(t.wasted_runs)                            AS wasted_runs,
  SUM(t.wasted_tokens)                          AS wasted_tokens,
  SUM(t.overhead_observed)                      AS overhead_observed,
  SUM(t.overhead_estimated)                     AS overhead_estimated,
  SUM(CASE WHEN t.overhead_missing > 0 THEN 1 ELSE 0 END) AS overhead_missing_tasks,
  SUM(CASE WHEN t.accepted = 1 AND b.tokens IS NOT NULL AND t.overhead_missing = 0 THEN 1 ELSE 0 END) AS comparable,
  SUM(CASE WHEN t.accepted = 1 AND b.tokens IS NOT NULL AND t.overhead_missing = 0 THEN b.tokens END) AS direct,
  SUM(CASE WHEN t.accepted = 1 AND b.tokens IS NOT NULL AND t.overhead_missing = 0
      THEN b.tokens - COALESCE(t.overhead_observed, 0) - COALESCE(t.overhead_estimated, 0) END) AS net,
  SUM(CASE WHEN t.accepted = 0 THEN COALESCE(t.overhead_observed, 0) + COALESCE(t.overhead_estimated, 0)
      ELSE 0 END)                               AS failed_overhead
FROM temp.sv_tasks t
LEFT JOIN temp.sv_base b ON b.task_type = t.task_type AND b.bucket = t.bucket
GROUP BY k
ORDER BY k
"""

_BUCKET_SQL = (
    "CASE WHEN context_tokens IS NULL OR context_tokens < 4000 THEN 's'"
    " WHEN context_tokens < 16000 THEN 'm' ELSE 'l' END"
)

_KEY_EXPR = {
    "all": "'all'",
    "worker": "t.worker_kind",
    "provider": "COALESCE(t.provider_id, '?')",
    "model": "COALESCE(t.model, '?')",
    "task_type": "t.task_type",
    "day": "(SELECT d.k FROM temp.sv_days d WHERE d.start <= t.first_at ORDER BY d.start DESC LIMIT 1)",
}


def _totals(row: sqlite3.Row | None, key: str) -> WorkerTotals:
    if row is None:
        return WorkerTotals(key=key)

    def opt(name: str) -> int | None:
        v = row[name]
        return None if v is None else round(v)

    comparable = int(row["comparable"] or 0)
    completed = int(row["completed"] or 0)
    has_estimate = comparable > 0
    direct = round(row["direct"]) if has_estimate else None
    net = round(row["net"] - (row["failed_overhead"] or 0)) if has_estimate else None
    pct = round(100.0 * net / direct, 1) if has_estimate and direct and net is not None else None
    observed, estimated = opt("overhead_observed"), opt("overhead_estimated")
    raw_credits = row["ai_credits"]
    return WorkerTotals(
        key=key,
        attempted_tasks=int(row["attempted"] or 0),
        completed_tasks=completed,
        failed_tasks=int(row["failed"] or 0),
        retry_count=int(row["retries"] or 0),
        cache_hits=int(row["cache_hits"] or 0),
        runs=int(row["runs"] or 0),
        input_tokens=opt("input_tokens"),
        output_tokens=opt("output_tokens"),
        total_tokens=opt("total_tokens"),
        runs_with_known_tokens=int(row["known_runs"] or 0),
        runs_with_estimated_tokens=int(row["estimated_runs"] or 0),
        runs_with_missing_tokens=int(row["missing_runs"] or 0),
        ai_credits=None if raw_credits is None else float(raw_credits),
        ai_credits_known_rows=int(row["ai_credits_known_rows"] or 0),
        wasted_runs=int(row["wasted_runs"] or 0),
        wasted_total_tokens=opt("wasted_tokens"),
        observed_claude_overhead_tokens=observed,
        estimated_claude_overhead_tokens=estimated,
        overhead_is_partial=observed is None or estimated is not None or int(row["overhead_missing_tasks"] or 0) > 0,
        comparable_tasks=comparable,
        estimated_direct_claude_tokens=direct,
        estimated_net_claude_tokens_saved=net,
        estimated_savings_percent=pct,
        estimate_coverage=round(comparable / completed, 3) if completed else None,
    )


def _latest_baselines(conn: sqlite3.Connection) -> tuple[str | None, int | None]:
    row = conn.execute(
        "SELECT version FROM savings_baselines ORDER BY created_at DESC, version DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None, None
    version = str(row[0])
    (n,) = conn.execute("SELECT SUM(sample_count) FROM savings_baselines WHERE version = ?", (version,)).fetchone()
    return version, int(n or 0)


def _fill_days(conn: sqlite3.Connection, zone: ZoneInfo) -> None:
    """Local-midnight boundaries (DST-correct) covering every task's first run."""
    lo, hi = conn.execute("SELECT MIN(first_at), MAX(first_at) FROM temp.sv_tasks").fetchone()
    if lo is None:
        return
    day = datetime.fromtimestamp(float(lo), UTC).astimezone(zone).date()
    last = datetime.fromtimestamp(float(hi), UTC).astimezone(zone).date()
    rows: list[tuple[float, str]] = []
    while day <= last and len(rows) <= 40_000:
        start = datetime(day.year, day.month, day.day, tzinfo=zone).timestamp()
        rows.append((start, day.isoformat()))
        day += timedelta(days=1)
    conn.executemany("INSERT INTO temp.sv_days(start, k) VALUES (?, ?)", rows)


MAX_BREAKDOWN_KEYS = 500

_TEMP_TABLES = ("temp.sv_tasks", "temp.sv_base", "temp.sv_days")


def build_report(
    conn: sqlite3.Connection, q: SavingsQuery, *, scope: str, worker_kind_label: str
) -> TokenSavingsReport:
    """Two-level aggregation in SQLite: runs -> logical tasks (temp table) -> report rows."""
    zone = ZoneInfo(q.timezone)
    version, sample_count = _latest_baselines(conn)
    where, args = _where(q)
    for t in _TEMP_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute(
        "CREATE TEMP TABLE sv_tasks AS SELECT g.*, "  # noqa: S608 - fixed SQL, placeholders only
        + _BUCKET_SQL
        + " AS bucket FROM ("
        + _GROUP_SQL.format(where=where)
        + ") g",
        args,
    )
    conn.execute(
        "CREATE TEMP TABLE sv_base AS SELECT task_type, size_bucket AS bucket, direct_claude_tokens AS tokens"
        " FROM savings_baselines WHERE version = ?",
        (version or "",),
    )
    conn.execute("CREATE TEMP TABLE sv_days (start REAL PRIMARY KEY, k TEXT NOT NULL)")
    if q.breakdown_by == "day":
        _fill_days(conn, zone)
    conn.row_factory = sqlite3.Row
    try:
        total_row = conn.execute(_ROLLUP_SQL.format(key=_KEY_EXPR["all"])).fetchone()
        worker_rows = conn.execute(_ROLLUP_SQL.format(key=_KEY_EXPR["worker"])).fetchall()
        key_rows = conn.execute(_ROLLUP_SQL.format(key=_KEY_EXPR[q.breakdown_by])).fetchall()
    finally:
        conn.row_factory = None
        for t in _TEMP_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {t}")
    totals = _totals(total_row, "all")
    warnings: list[str] = []
    if version is None:
        warnings.append("no direct-Claude baseline loaded: savings are not estimated (worker usage is still exact)")
    missing_ov = int(total_row["overhead_missing_tasks"] or 0) if total_row is not None else 0
    if missing_ov:
        warnings.append(f"{missing_ov} task(s) without Claude overhead data are excluded from estimates")
    if len(key_rows) > MAX_BREAKDOWN_KEYS:
        warnings.append(f"breakdown truncated to {MAX_BREAKDOWN_KEYS} keys")
        key_rows = key_rows[:MAX_BREAKDOWN_KEYS]
    page = key_rows[q.offset : q.offset + q.page_size]
    nxt = q.offset + q.page_size
    return TokenSavingsReport(
        scope=scope,
        start_at=q.start_at,
        end_at=q.end_at,
        timezone=q.timezone,
        session_id=q.session_id,
        worker_kind=worker_kind_label,
        totals=totals,
        by_worker=tuple(_totals(r, str(r["k"])) for r in worker_rows),
        breakdown_by=q.breakdown_by,
        breakdown=tuple(_totals(r, str(r["k"])) for r in page),
        next_cursor=str(nxt) if nxt < len(key_rows) else None,
        baseline_version=version,
        baseline_sample_count=sample_count,
        unknown_token_task_count=int(total_row["unknown_tasks"] or 0) if total_row is not None else 0,
        warnings=tuple(warnings),
    )
