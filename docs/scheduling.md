# Scheduling (W3)

`multi_agent_delegate.scheduling` owns queueing, admission, deadlines, cancellation and DAG ordering. It
imports only `multi_agent_delegate.contracts` and never inspects task outputs.

| Module | Public API |
|---|---|
| `dag.py` | `validate_graph(tasks, *, max_nodes=MAX_BATCH_NODES) -> list[str]` |
| `resources.py` | `ResourcePool`, `Reservation`, `Shortfall` |
| `scheduler.py` | `AsyncScheduler` (implements `contracts.Scheduler`), `FAIL_FAST_TRIGGERS` |

## Graph validation

`validate_graph` runs before any job of a batch is created. It returns a topological order
(dependencies first). Ties go to the lowest input index among the ready tasks, so the order is
deterministic. It raises `DelegateError(INVALID_INPUT)` for:

- more than `MAX_BATCH_NODES` tasks
- duplicate task ids
- a dependency on an unknown id
- a cycle. The message names a task that is on the cycle, not one that only sits downstream of it.

Messages contain task ids only, never prompt text.

## Resources

`ResourcePool(spec, pool_caps=None, *, pool_base_vram=None)`

- **Global slots:** `SchedulerSpec.global_slots`.
- **Per-pool caps:** the pool key is `ResourceEstimate.pool`, normally `provider_id/model_id`. Caps
  come from a mapping or a callable, typically `ModelProfile.concurrency_cap`. A pool with no cap is
  limited only by the global cap. Caps are clamped to at least 1.
- **One shared VRAM budget for all pools:** `capacity = vram_budget_bytes - vram_margin_bytes`.
  When `vram_budget_bytes` is `None`, only slots are enforced.
  - Each reservation charges `ResourceEstimate.vram_bytes` for its own KV cache and scratch memory.
  - `pool_base_vram`, if given, is charged **once per active pool**. This is meant for model weights:
    concurrent requests to the same model share them, so they must not be summed per job. The charge
    is taken when the pool's first job is admitted and returned when its last job releases.
- **Atomic reservation:** `try_reserve(est)` returns a `Reservation`, or a `Shortfall`
  (`POOL`, `GLOBAL` or `VRAM`) and reserves nothing.
- **Idempotent release:** `release(res)` is a no-op the second time and for `None`.
- **Feasibility:** `check_feasible(est)` raises `RESOURCE_EXHAUSTED` (`retryable=False`) when the
  request could never fit even on an idle system. The scheduler calls it at submit time, so such a
  request fails immediately instead of waiting forever.
- **Leak checks:** `in_use`, `vram_in_use`, `pool_in_use(pool)` and `live_reservations`.
- **Pressure hooks** (for the service):
  - `set_external_overload(active, *, slot_limit=1)`: while active, admit at most `slot_limit`
    global slots (never fewer than 1). Use it when a provider returns OVERLOADED (429/503) because
    other clients are contending.
  - `report_pressure(external_vram_bytes=n)`: VRAM measured in use by other processes, for example
    from NVML or Ollama `/api/ps`. It is subtracted from the room available for new admissions but
    does not make requests "infeasible".
  - Neither hook preempts running jobs. When either one relaxes, registered listeners run, and the
    scheduler re-dispatches straight away.

Every method is synchronous. Within one event loop that makes check-and-commit atomic without a
lock.

## Scheduler

```python
AsyncScheduler(
    worker: WorkerCallback,
    estimator: ResourceEstimator,
    spec: SchedulerSpec,
    clock: Clock,
    pool_caps: Mapping[str, int] | Callable[[str], int] | None = None,
    *,
    pool_base_vram: Mapping[str, int] | Callable[[str], int] | None = None,
    pool: ResourcePool | None = None,          # inject instead of caps/base
    id_factory: Callable[[], str] | None = None,  # default "job-1", "job-2", ...
    warm_window_s: float = 0.0,
    cancel_grace_s: float | None = 5.0,
    deadline_timers: bool = True,
    max_retained: int = 4096,
)
```

### Admission and ordering

- **Bounded queue:** a submit that would take the number of queued jobs (including jobs waiting on
  dependencies) above `max_queue` raises OVERLOADED. A batch is all-or-nothing.
- **Submit-time checks:** the estimator runs at submit time. A non-`DelegateError` raised by the
  estimator becomes `INVALID_INPUT` with a generic message. Infeasible requests raise
  `RESOURCE_EXHAUSTED`.
- **Ready jobs:** queued jobs whose dependencies have all SUCCEEDED. They are sorted by
  `(-effective_rank, cold, seq)`:
  - `effective_rank = priority.rank + floor(waited_s / aging_s)`. Each `aging_s` spent waiting
    raises a job by one level, so LOW work cannot starve: a LOW job overtakes a fresh HIGH job after
    `2 * aging_s` (a tie that FIFO then breaks in its favour).
  - `seq` is submission order, which gives FIFO within an effective level.
  - `cold` is the optional **warm-model grouping**, enabled when `warm_window_s > 0`. Within the
    *same effective level*, a job whose pool already has running work may overtake a job of an idle
    pool, but only while the idle-pool job has waited less than `warm_window_s`. Grouping never
    crosses priority levels and its delay is bounded, so FIFO-with-aging fairness still holds. It is
    off by default.
- **Admission pass:** jobs are admitted in that order.
  - A job blocked by **its own pool cap** is skipped, together with later jobs of the same pool.
    Other pools do not compete for that pool's slots.
  - A job blocked by a **shared resource** (global slots or VRAM) ends the pass. There is no
    backfill, so a stream of small jobs cannot starve a large one.
- **No lock around work:** bookkeeping runs synchronously; the worker runs in its own task. No lock
  is ever held while the worker is awaited.

### Lifecycle

`QUEUED -> PREPARING -> RUNNING -> terminal`. Every change is checked against
`STATUS_TRANSITIONS`; an illegal one raises `RuntimeError`. `transitions(job_id)` returns the
history.

| Event | Result |
|---|---|
| Worker returns a terminal `TaskResult` legal from RUNNING | That result, with `job_id`, `task_id` and `timing.queue_ms` filled in by the scheduler |
| Worker returns anything else (non-terminal, BLOCKED, not a `TaskResult`) | FAILED, `PROVIDER_ERROR` |
| Worker raises `DelegateError` | FAILED with `e.to_info()`. If it is `CANCELLED`, the result is CANCELLED instead |
| Worker raises any other exception | FAILED, `PROVIDER_ERROR`, generic message (`str(e)` is never exposed) |
| Still queued at the deadline | EXPIRED, `TIMEOUT`. The job never starts |
| Running at the deadline | Token cancelled. The result is EXPIRED, `TIMEOUT`, whatever the worker returns |
| `cancel()` on a queued job | Removed from the queue, CANCELLED, never starts |
| `cancel()` on a running job | Token cancelled. The result is CANCELLED, whatever the worker returns |
| Worker ignores the token for `cancel_grace_s` | Its task is hard-cancelled (`CancelledError` runs its `finally` blocks) |
| A dependency ends in anything other than SUCCEEDED | BLOCKED, `DEPENDENCY_FAILED`, applied transitively. Unrelated jobs keep running |
| `fail_fast=True` and a batch job ends FAILED / EXPIRED / NEEDS_ESCALATION | The batch's still-queued jobs become CANCELLED. Descendants of the failed job become BLOCKED first. Running siblings are left alone. A user `cancel()` does not trigger fail-fast |
| `shutdown()` | Queued jobs become CANCELLED. Running jobs have their tokens cancelled and their tasks hard-cancelled, and the scheduler awaits them. Timers stop. Every permit is released. Later submits raise OVERLOADED (`retryable=False`) |

- **Deadlines:** the deadline is absolute: `monotonic()` at submit plus `timeout_ms`.
- **Permits:** permits are released on every path. The runner releases in `finally`, and a
  done-callback finalises a runner that was cancelled before its first step.
- **Retries:** the scheduler never retries; that is the service's job.

### Single submits with dependencies

`submit(req, batch_id)` resolves `dependency_ids` against earlier jobs with the same `batch_id`.
An unknown id raises `INVALID_INPUT`. A dependency that already failed blocks the new job
immediately. A `batch_id` may be reused by `submit_batch` only after all of its previous jobs have
finished.

### Clocks

Timers sleep on the injected clock:

- Tests use `FakeClock(auto_advance=False)` and `advance()`.
- With an **auto-advancing** `FakeClock`, every sleep jumps virtual time forward, so the per-job
  deadline timers would fire at once. In that case pass `deadline_timers=False`. Deadlines are then
  enforced lazily: queued jobs expire on the next dispatch pass, and results that arrive after the
  deadline become EXPIRED. Hard-cancel grace has the same caveat, so consider `cancel_grace_s=None`.

## Integration notes for the service (W8)

```python
def estimator(req: TaskRequest) -> ResourceEstimate:
    profile = registry.route(req)  # chosen provider/model
    kv = (profile.estimated_kv_bytes_per_token or DEFAULT_KV) * (req.context_tokens + req.max_output_tokens)
    return ResourceEstimate(pool=f"{profile.provider_id}/{profile.model_id}", slots=1, vram_bytes=kv)


scheduler = AsyncScheduler(
    worker,
    estimator,
    cfg.scheduler,
    clock,
    pool_caps=lambda key: registry.by_pool(key).concurrency_cap,
    pool_base_vram=lambda key: registry.by_pool(key).estimated_weights_bytes or 0,
)
# on provider OVERLOADED:  scheduler.pool.set_external_overload(True)  ... later False
# on measured contention:  scheduler.pool.report_pressure(external_vram_bytes=n)
```

- **Estimator must be deterministic:** the estimator runs at submit time, so routing has to be
  decided by then. A job never switches models mid-flight.
- **Pool caps:** cap each pool by the daemon's real parallelism as well
  (`min(concurrency_cap, ProviderSpec.server_parallel)`). The scheduler cannot change Ollama's
  `OLLAMA_NUM_PARALLEL`.
