# Storage, cache and telemetry (W5)

Package: `multi_agent_delegate.storage`. Depends only on `multi_agent_delegate.contracts`, stdlib `sqlite3`
and, optionally, `pynvml` (`nvidia-ml-py`, extra `nvml`).

## Opening

```python
from multi_agent_delegate.storage import open_store

store = await open_store(config, data_dir)  # SqliteStore, satisfies contracts.Store
interrupted = await store.recover_interrupted()  # once, at service startup
...
await store.close()
```

`open_store(config, data_dir, clock=None)` resolves `config.storage.path`: absolute paths are used
as-is, `~` is expanded, relative paths resolve under `data_dir`. Parent directories are created.
Lower level: `await SqliteStore.open(path, spec, clock)`.

## Concurrency model

One `sqlite3.Connection` lives on one dedicated worker thread (single-worker
`ThreadPoolExecutor`). Every coroutine submits its work there via `run_in_executor`:

- statements from any number of concurrent coroutines are serialized in submission order, so the
  store never contends with itself and never reports `database is locked` internally;
- the event loop never blocks on disk I/O;
- the connection is only touched from the thread that created it.

Contention with *other* connections (another process, another store on the same file, a backup
tool) uses SQLite's busy handler: `PRAGMA busy_timeout = StorageSpec.busy_timeout_ms`. Writes start
with `BEGIN IMMEDIATE`, so the write lock is taken up front (a deferred read→write upgrade in WAL
mode can fail without consulting the busy handler). If the lock is not obtained in time the call
raises `DelegateError(STORAGE_ERROR, retryable=True)`; it does not hang. Readers are never blocked
by a writer (WAL).

Pragmas: `journal_mode=WAL` (a target that cannot do WAL, such as `:memory:`, is refused),
`synchronous=NORMAL`, `foreign_keys=ON`, `secure_delete=ON`. The connection is in autocommit mode
and every write is one explicit transaction, rolled back on any error.

All failures surface as `DelegateError(STORAGE_ERROR)`; messages never include the DB path.

## Migrations

`storage/migrations.py`: forward-only, versioned, recorded in `schema_migrations(version, name,
applied_at)`.

| Version | Name | Content |
|---|---|---|
| 1 | initial | `jobs`, `metrics` (+ `recorded_at` index), `cache_entries` |
| 2 | recovery_and_lru | `jobs.interrupted`, `jobs.run_id`, `jobs_status` index, `cache_entries.last_accessed_at` (+ LRU index) |

- No `schema_migrations` table = version 0; unrelated tables already in the file are left alone.
- Each migration runs with its `schema_migrations` row in one `BEGIN IMMEDIATE` transaction and
  re-checks the version inside it, so concurrent openers do not double-apply and a failure leaves
  the previous version intact.
- A file whose version is newer than `LATEST_VERSION` is refused with `STORAGE_ERROR` before
  anything is written (the check runs before the WAL switch). Corrupt / non-SQLite files are also
  `STORAGE_ERROR`.
- Released migrations are never edited; add a new version.

## Cache (spec §8, T09)

Key: `CacheKey.digest()` (SHA-256 over provider id, model id, model digest, template version,
params hash, context hash, schema hash, validation version). Any change in any field is a miss.

| Setting | Behaviour |
|---|---|
| `store_content=False` (default) | `put_cache` writes metadata only: key digest, provider/model id (scrubbed), `created_at`, `last_accessed_at`, serialized byte size. `get_cache` always returns `None`. |
| `store_content=True` | The serialized `TaskResult` is stored and returned on a fresh hit exactly as stored (the caller sets `cache_hit`). Entries written without content are never served. |
| non-`SUCCEEDED` results | never written. |
| `model_digest` empty / `unknown` / `none` / `null` / `?` / `n/a` | refused unless `allow_unresolved_model_cache=True`. |
| `cache_ttl_s` | checked on read against `created_at`; expired rows are deleted and reported as a miss. |
| `cache_max_entries` | after each insert, least-recently-used rows (by `last_accessed_at`, refreshed on hit) are evicted. `0` keeps nothing. |

Refusals are silent no-ops (the `Store` protocol has no "refused" signal); `cache_allowed(key,
result)` exposes the rule. A stored payload that no longer validates as `TaskResult` is dropped and
treated as a miss.

`purge_cache(older_than=None) -> int`: `older_than` is an **age in seconds**; `None` deletes
everything. `cache_stats() -> {"entries", "with_content", "bytes"}`.

## Jobs and restart recovery

`record_job(record)` upserts by `job_id`; `created_at` keeps its first value, everything else is
last-write-wins. Each row is tagged with the store instance's random `run_id`.

`recover_interrupted() -> list[str]` marks every non-terminal job written by a *previous* store
instance (different or missing `run_id`) as `status=failed`, `error_code=PROVIDER_ERROR`
(`INTERRUPTED_ERROR_CODE`), `interrupted=1`, and returns their ids. It never replays anything and
is idempotent. It assumes one live writer process per DB file: call it once at startup before
accepting work, not while another process is using the same file.

Helpers: `get_job(job_id)`, `interrupted_job_ids()`.

## Metrics and exports

`record_metrics(sample)` appends one row per `MetricSample`.
`query_metrics(query) -> MetricsSummary` filters on `since`/`until` (inclusive, `recorded_at`),
`task_type`, `model_id`, then takes the **most recent** `limit` samples.

- Percentiles (`p50_total_ms`, `p95_total_ms`): linear interpolation between closest ranks, the
  "inclusive" definition — `rank = (n-1)·q/100` — identical to
  `statistics.quantiles(method="inclusive")`, NumPy's default and Excel `PERCENTILE.INC`. One value
  → that value; none → `None`.
- Means and sums use only known values. **If every value is unknown the result is `None`, never
  0.** `estimated_claude_tokens_avoided` is always `None` here (no observed baseline in storage).

`export_json(query) -> str`: `{"schema": "multi_agent_delegate.metrics.v1", "query", "summary",
"samples"}`; unknown values are `null`.
`export_csv(query) -> str`: header = `METRIC_COLUMNS`; unknown values are **empty cells** (never
`0`); booleans `true`/`false`; string cells starting with `= + - @` are prefixed with `'` to
neutralise spreadsheet formula injection.

Exports contain only the persisted metric columns: ids, enums, numbers, timestamps.

## Data minimisation and redaction (T11)

The DB and exports never hold raw prompts, file contents, absolute paths or secrets:

- The schema has no column for prompts or content except `cache_entries.content`.
- Every free-form string (`job_id`, `task_id`, `batch_id`, `provider_id`, `model_id`, the cache
  key's provider/model id, and query filters) passes `redaction.scrub`. A value that looks like an
  absolute or home path (`C:\`, `C:/`, UNC `\\`, `//host`, `/home/…`, `/Users/…`, `~/`,
  `%USERPROFILE%`, `$HOME`, `\Users\`), a credential (AWS `AKIA…`, GitHub `ghp_…`/`github_pat_…`,
  `sk-…`, Slack `xox?-`, Google `AIza…`, JWTs, PEM private-key headers, `password=`/`token=`/
  `api_key:` assignments), contains control characters or exceeds 256 chars is replaced by
  `redacted:<first 16 hex of SHA-256>` — deterministic, so ids stay unique, not reversible for
  high-entropy secrets. `error_code` must additionally match `[A-Za-z0-9_.:-]{1,64}`.
- `secure_delete=ON` zeroes freed pages, so purged cache content does not linger in the file.

**Documented exception:** with `store_content=True` the cache stores the full serialized
`TaskResult` — model output that may quote workspace files. It is off by default; enable it only
for trusted workspaces, and use `purge_cache()` to remove it.

## GPU telemetry

`probe_gpu(index=0) -> GpuSnapshot | None` — one NVML reading (`name`, `driver_version`,
`used_bytes`, `total_bytes`, `free_bytes`). `pynvml` is imported lazily; missing module, missing
driver or any NVML error → `None` (unknown, never 0). Blocking for ~1 ms; wrap in
`asyncio.to_thread` on hot paths.

`PeakVramSampler(clock, *, interval_s=0.25, probe=None)` — async context manager for benchmarks.
Samples on entry, every `interval_s` on the injected clock, and on exit. Exposes
`peak_used_bytes`, `baseline_used_bytes`, `peak_delta_bytes`, `last`, `samples`,
`failed_samples`; peaks stay `None` when no sample succeeded.

## Tests

- `tests/unit/storage/` — redaction, percentile (Hypothesis vs `statistics.quantiles`), summary
  nulls, CSV cells, path resolution, NVML probe/fallback, sampler.
- `tests/integration/storage/` — real SQLite files in `tmp_path`, `FakeClock`: migrations,
  T09 cache rules, T11 raw-byte scans of the DB/WAL/exports, 200 concurrent writers, lock
  contention under/over `busy_timeout`, restart recovery, factory.
