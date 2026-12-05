"""Resource-aware asyncio scheduler implementing ``contracts.Scheduler`` (spec §6).

Concurrency model
    All bookkeeping happens in synchronous methods; each runs to completion without yielding, so
    the event loop itself provides mutual exclusion. The only ``await`` points are the worker call
    (inside a per-job runner task), deadline/grace timers and ``wait``/``shutdown``. No lock is ever
    held while the worker runs.

Dispatch order (see docs/scheduling.md)
    Ready jobs (queued, all dependencies SUCCEEDED) are ordered by
    ``(-effective_rank, cold, seq)`` where ``effective_rank = priority.rank + floor(waited /
    aging_s)``, ``seq`` is submission order and ``cold`` is the optional warm-pool preference.
    Jobs are admitted in that order. A job blocked only by its *own pool* cap is skipped (other
    pools do not compete for that pool); a job blocked by a *shared* resource (global slots or
    VRAM) stops the pass, so smaller jobs cannot overtake and starve it.
"""

from __future__ import annotations

import asyncio
import itertools
import math
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from multi_agent_delegate.contracts import (
    CancellationToken,
    Clock,
    DelegateError,
    ErrorCode,
    ErrorInfo,
    ResourceEstimator,
    SchedulerSpec,
    WorkerCallback,
)
from multi_agent_delegate.contracts.models import (
    STATUS_TRANSITIONS,
    BatchRequest,
    JobSnapshot,
    ResourceEstimate,
    Status,
    TaskRequest,
    TaskResult,
    Timing,
)

from .dag import validate_graph
from .resources import PoolBaseVram, PoolCaps, Reservation, ResourcePool, Shortfall

#: Outcomes that trigger ``fail_fast`` cancellation of a batch's not-yet-started jobs.
FAIL_FAST_TRIGGERS: frozenset[Status] = frozenset({Status.FAILED, Status.EXPIRED, Status.NEEDS_ESCALATION})

_GENERIC_WORKER_ERROR = "worker failed with an unexpected internal error"


class _Batch:
    __slots__ = ("batch_id", "fail_fast", "jobs")

    def __init__(self, batch_id: str, fail_fast: bool) -> None:
        self.batch_id = batch_id
        self.fail_fast = fail_fast
        self.jobs: list[_Job] = []


@dataclass(eq=False)
class _Job:
    job_id: str
    request: TaskRequest
    batch_id: str | None
    seq: int
    estimate: ResourceEstimate
    enqueued_mono: float
    deadline_at: float
    token: CancellationToken
    snapshot: JobSnapshot
    done: asyncio.Future[TaskResult]
    deps: list[_Job] = field(default_factory=list)
    dependents: list[_Job] = field(default_factory=list)
    batch: _Batch | None = None
    history: list[Status] = field(default_factory=lambda: [Status.QUEUED])
    started_mono: float | None = None
    reservation: Reservation | None = None
    runner: asyncio.Task[None] | None = None
    deadline_timer: asyncio.Task[None] | None = None
    grace_timer: asyncio.Task[None] | None = None
    cancel_requested: str | None = None
    expire_requested: bool = False
    hard_cancelled: bool = False

    @property
    def status(self) -> Status:
        return self.snapshot.status


def _counter_ids() -> Callable[[], str]:
    counter = itertools.count(1)
    return lambda: f"job-{next(counter)}"


def _error(code: ErrorCode, msg: str) -> ErrorInfo:
    return ErrorInfo(code=code, retryable=False, safe_message=msg)


class AsyncScheduler:
    """Admission-controlled executor of tasks and task DAGs.

    Args:
        worker: does the work; receives the request and the job's cancellation token.
        estimator: maps a request to its pool key, slots and per-request VRAM.
        spec: global slots, queue bound, VRAM budget/margin, aging period.
        clock: injected time source (deadlines, aging, timestamps).
        pool_caps: per-pool slot caps (e.g. ``ModelProfile.concurrency_cap``); missing pools are
            limited only by the global cap.
        pool_base_vram: per-pool VRAM charged once while the pool is active (model weights).
        pool: inject a pre-built ``ResourcePool`` instead (then ``pool_caps``/``pool_base_vram``
            must be omitted).
        id_factory: job id generator; default is a deterministic ``job-1, job-2, ...`` counter.
        warm_window_s: within the same effective priority level, jobs of a pool that is already
            running may overtake colder jobs that have waited less than this. 0 disables it.
        cancel_grace_s: after a running job's token is cancelled (cancel/deadline), the worker
            task is hard-cancelled if it has not returned within this many clock seconds.
            ``None`` waits for the worker indefinitely.
        deadline_timers: arm a clock timer per job so deadlines fire on time. With ``False``,
            deadlines are enforced lazily (on dispatch passes and when a worker returns); use that
            with an auto-advancing fake clock, where sleeping jumps virtual time.
        max_retained: number of finished jobs kept for ``status``/``wait`` before the oldest are
            forgotten.
    """

    def __init__(
        self,
        worker: WorkerCallback,
        estimator: ResourceEstimator,
        spec: SchedulerSpec,
        clock: Clock,
        pool_caps: PoolCaps | None = None,
        *,
        pool_base_vram: PoolBaseVram | None = None,
        pool: ResourcePool | None = None,
        id_factory: Callable[[], str] | None = None,
        warm_window_s: float = 0.0,
        cancel_grace_s: float | None = 5.0,
        deadline_timers: bool = True,
        max_retained: int = 4096,
    ) -> None:
        if pool is not None and (pool_caps is not None or pool_base_vram is not None):
            raise ValueError("pass either pool or pool_caps/pool_base_vram, not both")
        self._worker = worker
        self._estimator = estimator
        self._spec = spec
        self._clock = clock
        self.pool = pool if pool is not None else ResourcePool(spec, pool_caps, pool_base_vram=pool_base_vram)
        self.pool.add_listener(self._dispatch)
        self._ids = id_factory or _counter_ids()
        self._warm_window_s = warm_window_s
        self._cancel_grace_s = cancel_grace_s
        self._deadline_timers = deadline_timers
        self._max_retained = max_retained
        self._seq = itertools.count()
        self._jobs: dict[str, _Job] = {}
        self._queued: dict[str, _Job] = {}
        self._running: dict[str, _Job] = {}
        self._finished: list[str] = []
        self._by_task: dict[tuple[str | None, str], _Job] = {}
        self._batches: dict[str, _Batch] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._closed = False
        self._dispatching = False
        self._redispatch = False

    # ================================================================== public API

    async def submit(self, request: TaskRequest, batch_id: str | None = None) -> str:
        self._ensure_open()
        self._ensure_capacity(1)
        deps: list[_Job] = []
        for dep_id in request.dependency_ids:
            dep = self._by_task.get((batch_id, dep_id))
            if dep is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, f"task {request.task_id} depends on unknown task {dep_id}")
            deps.append(dep)
        est = self._estimate(request)
        job = self._new_job(request, batch_id, est, deps, None)
        self._after_enqueue([job])
        return job.job_id

    async def submit_batch(self, batch: BatchRequest) -> list[str]:
        self._ensure_open()
        order = validate_graph(batch.tasks)
        existing = self._batches.get(batch.batch_id)
        if existing is not None and any(not j.status.terminal for j in existing.jobs):
            raise DelegateError(ErrorCode.INVALID_INPUT, f"batch {batch.batch_id} is already active")
        self._ensure_capacity(len(batch.tasks))
        estimates = {t.task_id: self._estimate(t) for t in batch.tasks}
        by_id = {t.task_id: t for t in batch.tasks}
        group = _Batch(batch.batch_id, batch.fail_fast)
        created: dict[str, _Job] = {}
        for task_id in order:  # dependencies are created before their dependents
            req = by_id[task_id]
            deps = [created[d] for d in req.dependency_ids]
            created[task_id] = self._new_job(req, batch.batch_id, estimates[task_id], deps, group)
        group.jobs = [created[t.task_id] for t in batch.tasks]
        self._batches[batch.batch_id] = group
        self._after_enqueue(group.jobs)
        return [j.job_id for j in group.jobs]

    async def wait(self, job_id: str) -> TaskResult:
        job = self._jobs.get(job_id)
        if job is None:
            raise DelegateError(ErrorCode.INVALID_INPUT, "unknown job id")
        return await asyncio.shield(job.done)

    async def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status.terminal:
            return False
        self._cancel_job(job, "cancelled by caller")
        self._dispatch()
        return True

    def status(self, job_id: str) -> JobSnapshot | None:
        job = self._jobs.get(job_id)
        return None if job is None else job.snapshot

    def transitions(self, job_id: str) -> tuple[Status, ...]:
        """Every status the job has been in, in order (diagnostics and tests)."""
        job = self._jobs.get(job_id)
        return () if job is None else tuple(job.history)

    @property
    def queued_count(self) -> int:
        return len(self._queued)

    @property
    def running_count(self) -> int:
        return len(self._running)

    async def shutdown(self) -> None:
        """Cancel everything, wait for runners to unwind and release every permit. Idempotent."""
        self._closed = True
        for job in list(self._queued.values()):
            if not job.status.terminal:
                self._finish(job, self._made(job, Status.CANCELLED, ErrorCode.CANCELLED, "scheduler shut down"))
        running = list(self._running.values())
        for job in running:
            job.cancel_requested = job.cancel_requested or "scheduler shut down"
            job.token.cancel("scheduler shut down")
            self._hard_cancel(job)
        runners = [j.runner for j in running if j.runner is not None]
        if runners:
            await asyncio.gather(*runners, return_exceptions=True)
        background = list(self._background)
        for t in background:
            t.cancel()
        if background:
            await asyncio.gather(*background, return_exceptions=True)

    # ================================================================== submission helpers

    def _ensure_open(self) -> None:
        if self._closed:
            raise DelegateError(ErrorCode.OVERLOADED, "scheduler is shut down", retryable=False)

    def _ensure_capacity(self, n: int) -> None:
        if len(self._queued) + n > self._spec.max_queue:
            raise DelegateError(
                ErrorCode.OVERLOADED, f"queue is full ({len(self._queued)} of {self._spec.max_queue} queued)"
            )

    def _estimate(self, request: TaskRequest) -> ResourceEstimate:
        try:
            est = self._estimator(request)
        except DelegateError:
            raise
        except Exception:
            raise DelegateError(
                ErrorCode.INVALID_INPUT, f"could not estimate resources for task {request.task_id}"
            ) from None
        self.pool.check_feasible(est)
        return est

    def _new_job(
        self,
        request: TaskRequest,
        batch_id: str | None,
        est: ResourceEstimate,
        deps: list[_Job],
        batch: _Batch | None,
    ) -> _Job:
        job_id = self._ids()
        if job_id in self._jobs:
            raise DelegateError(ErrorCode.INVALID_INPUT, "job id generator produced a duplicate id")
        mono = self._clock.monotonic()
        snap = JobSnapshot(
            job_id=job_id,
            task_id=request.task_id,
            batch_id=batch_id,
            status=Status.QUEUED,
            priority=request.priority,
            enqueued_at=self._clock.now(),
        )
        job = _Job(
            job_id=job_id,
            request=request,
            batch_id=batch_id,
            seq=next(self._seq),
            estimate=est,
            enqueued_mono=mono,
            deadline_at=mono + request.timeout_ms / 1000.0,
            token=CancellationToken(),
            snapshot=snap,
            done=asyncio.get_running_loop().create_future(),
            deps=deps,
            batch=batch,
        )
        for d in deps:
            d.dependents.append(job)
        self._jobs[job_id] = job
        self._queued[job_id] = job
        self._by_task[(batch_id, request.task_id)] = job
        return job

    def _after_enqueue(self, jobs: list[_Job]) -> None:
        for job in jobs:
            if job.status.terminal:
                continue
            failed = next((d for d in job.deps if d.status.terminal and d.status is not Status.SUCCEEDED), None)
            if failed is not None:
                self._block(job, failed)
                continue
            if self._deadline_timers:
                job.deadline_timer = self._spawn(self._deadline_watch(job))
        self._dispatch()

    # ================================================================== state machine

    def _set_status(self, job: _Job, new: Status, **update: object) -> None:
        old = job.status
        if new not in STATUS_TRANSITIONS[old]:
            raise RuntimeError(f"illegal status transition {old} -> {new} for {job.job_id}")
        job.history.append(new)
        job.snapshot = job.snapshot.model_copy(update={"status": new, **update})

    def _timing(self, job: _Job) -> Timing:
        now = self._clock.monotonic()
        started = job.started_mono if job.started_mono is not None else now
        return Timing(
            queue_ms=max(0.0, (started - job.enqueued_mono) * 1000.0),
            total_ms=max(0.0, (now - job.enqueued_mono) * 1000.0),
        )

    def _made(self, job: _Job, status: Status, code: ErrorCode, msg: str) -> TaskResult:
        return TaskResult(
            task_id=job.request.task_id,
            job_id=job.job_id,
            status=status,
            timing=self._timing(job),
            error=_error(code, msg),
        )

    def _finish(self, job: _Job, result: TaskResult) -> None:
        """Move ``job`` to its terminal status, release its permits and handle the fallout."""
        if job.status.terminal:  # pragma: no cover - callers check; kept as a guard
            return
        self._set_status(job, result.status, finished_at=self._clock.now(), error=result.error)
        self._queued.pop(job.job_id, None)
        self._running.pop(job.job_id, None)
        self.pool.release(job.reservation)
        job.reservation = None
        for timer in (job.deadline_timer, job.grace_timer):
            if timer is not None and timer is not asyncio.current_task():
                timer.cancel()
        job.deadline_timer = job.grace_timer = None
        if not job.done.done():
            job.done.set_result(result)
        self._finished.append(job.job_id)
        if result.status is not Status.SUCCEEDED:
            for child in list(job.dependents):
                if child.status is Status.QUEUED:
                    self._block(child, job)
            if job.batch is not None and job.batch.fail_fast and result.status in FAIL_FAST_TRIGGERS:
                for sibling in job.batch.jobs:
                    if sibling.status is Status.QUEUED:
                        self._finish(
                            sibling,
                            self._made(
                                sibling,
                                Status.CANCELLED,
                                ErrorCode.CANCELLED,
                                f"cancelled by fail_fast after task {job.request.task_id} did not succeed",
                            ),
                        )
        self._prune()

    def _block(self, job: _Job, dep: _Job) -> None:
        self._finish(
            job,
            self._made(
                job,
                Status.BLOCKED,
                ErrorCode.DEPENDENCY_FAILED,
                f"dependency {dep.request.task_id} did not succeed ({dep.status.value})",
            ),
        )

    def _prune(self) -> None:
        excess = len(self._finished) - self._max_retained
        if excess <= 0:
            return
        drop, self._finished = self._finished[:excess], self._finished[excess:]
        for job_id in drop:
            job = self._jobs.pop(job_id)
            key = (job.batch_id, job.request.task_id)
            if self._by_task.get(key) is job:
                del self._by_task[key]
            batch = job.batch
            if (
                batch is not None
                and self._batches.get(batch.batch_id) is batch
                and all(j.job_id not in self._jobs for j in batch.jobs)
            ):
                del self._batches[batch.batch_id]
            job.dependents.clear()

    def _cancel_job(self, job: _Job, reason: str) -> None:
        if job.status is Status.QUEUED:
            self._finish(job, self._made(job, Status.CANCELLED, ErrorCode.CANCELLED, reason))
            return
        job.cancel_requested = job.cancel_requested or reason
        self._interrupt(job, reason)

    def _interrupt(self, job: _Job, reason: str) -> None:
        job.token.cancel(reason)
        if self._cancel_grace_s is not None and job.grace_timer is None:
            job.grace_timer = self._spawn(self._grace_watch(job, self._cancel_grace_s))

    def _expire_running(self, job: _Job) -> None:
        job.expire_requested = True
        self._interrupt(job, "deadline exceeded")

    def _hard_cancel(self, job: _Job) -> None:
        if job.runner is not None and not job.runner.done():
            job.hard_cancelled = True
            job.runner.cancel()

    # ================================================================== dispatch

    def _effective_rank(self, job: _Job, now: float) -> int:
        waited = max(0.0, now - job.enqueued_mono)
        return job.request.priority.rank + math.floor(waited / self._spec.aging_s)

    def _order_key(self, job: _Job, now: float) -> tuple[int, int, int]:
        cold = 0
        if self._warm_window_s > 0 and self.pool.pool_in_use(job.estimate.pool) == 0:
            cold = 1 if now - job.enqueued_mono < self._warm_window_s else 0
        return (-self._effective_rank(job, now), cold, job.seq)

    def _dispatch(self) -> None:
        if self._dispatching:
            self._redispatch = True
            return
        self._dispatching = True
        try:
            while True:
                self._redispatch = False
                self._dispatch_pass()
                if not self._redispatch:
                    break
        finally:
            self._dispatching = False

    def _dispatch_pass(self) -> None:
        if self._closed:
            return
        now = self._clock.monotonic()
        for job in list(self._queued.values()):  # lazy expiry also covers deadline_timers=False
            if job.status is Status.QUEUED and now >= job.deadline_at:
                self._finish(job, self._made(job, Status.EXPIRED, ErrorCode.TIMEOUT, "deadline exceeded while queued"))
        ready = [j for j in self._queued.values() if all(d.status is Status.SUCCEEDED for d in j.deps)]
        ready.sort(key=lambda j: self._order_key(j, now))
        blocked_pools: set[str] = set()
        for job in ready:
            if job.estimate.pool in blocked_pools:
                continue
            got = self.pool.try_reserve(job.estimate)
            if isinstance(got, Reservation):
                self._start(job, got)
            elif got is Shortfall.POOL:
                blocked_pools.add(job.estimate.pool)
            else:
                break

    def _start(self, job: _Job, reservation: Reservation) -> None:
        job.reservation = reservation
        del self._queued[job.job_id]
        self._running[job.job_id] = job
        job.started_mono = self._clock.monotonic()
        self._set_status(job, Status.PREPARING, started_at=self._clock.now())
        self._set_status(job, Status.RUNNING)
        job.runner = asyncio.get_running_loop().create_task(self._run(job))
        job.runner.add_done_callback(lambda _t: self._runner_done(job))

    def _runner_done(self, job: _Job) -> None:
        """Safety net: a runner cancelled before its first step never reaches its handlers."""
        if not job.status.terminal:
            self._finish(job, self._interrupted(job, "worker was stopped before it started"))
            self._dispatch()

    # ================================================================== runner and timers

    async def _run(self, job: _Job) -> None:
        try:
            result = await self._invoke(job)
        except asyncio.CancelledError:
            foreign = not job.hard_cancelled
            if not job.status.terminal:
                self._finish(job, self._interrupted(job, "worker was stopped after cancellation"))
            self._dispatch()
            if foreign:
                raise
            return
        finally:
            self.pool.release(job.reservation)  # idempotent; covers every exit path
        if not job.status.terminal:
            self._finish(job, result)
        self._dispatch()

    async def _invoke(self, job: _Job) -> TaskResult:
        try:
            raw = await self._worker(job.request, job.token)
        except DelegateError as e:
            return self._from_error(job, e)
        except asyncio.CancelledError:
            raise
        except Exception:
            return self._from_error(job, DelegateError(ErrorCode.PROVIDER_ERROR, _GENERIC_WORKER_ERROR))
        return self._from_result(job, raw)

    def _past_deadline(self, job: _Job) -> bool:
        return job.expire_requested or self._clock.monotonic() >= job.deadline_at

    def _interrupted(self, job: _Job, msg: str) -> TaskResult:
        if job.expire_requested:
            return self._made(job, Status.EXPIRED, ErrorCode.TIMEOUT, "deadline exceeded while running")
        return self._made(job, Status.CANCELLED, ErrorCode.CANCELLED, job.cancel_requested or msg)

    def _from_error(self, job: _Job, e: DelegateError) -> TaskResult:
        if self._past_deadline(job):
            return self._made(job, Status.EXPIRED, ErrorCode.TIMEOUT, "deadline exceeded while running")
        if job.cancel_requested is not None:
            return self._made(job, Status.CANCELLED, ErrorCode.CANCELLED, job.cancel_requested)
        status = Status.CANCELLED if e.code is ErrorCode.CANCELLED else Status.FAILED
        return TaskResult(
            task_id=job.request.task_id, job_id=job.job_id, status=status, timing=self._timing(job), error=e.to_info()
        )

    def _from_result(self, job: _Job, raw: object) -> TaskResult:
        if self._past_deadline(job):
            return self._made(job, Status.EXPIRED, ErrorCode.TIMEOUT, "deadline exceeded while running")
        if job.cancel_requested is not None:
            return self._made(job, Status.CANCELLED, ErrorCode.CANCELLED, job.cancel_requested)
        if (
            not isinstance(raw, TaskResult)
            or not raw.status.terminal
            or raw.status not in STATUS_TRANSITIONS[Status.RUNNING]
        ):
            return self._made(job, Status.FAILED, ErrorCode.PROVIDER_ERROR, "worker returned an invalid result")
        timing = raw.timing.model_copy(update={"queue_ms": self._timing(job).queue_ms})
        return raw.model_copy(update={"job_id": job.job_id, "task_id": job.request.task_id, "timing": timing})

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _deadline_watch(self, job: _Job) -> None:
        while not job.status.terminal:
            remaining = job.deadline_at - self._clock.monotonic()
            if remaining > 0:
                await self._clock.sleep(remaining)
                continue
            job.deadline_timer = None
            if job.status is Status.QUEUED:
                self._finish(job, self._made(job, Status.EXPIRED, ErrorCode.TIMEOUT, "deadline exceeded while queued"))
                self._dispatch()
            else:
                self._expire_running(job)
            return

    async def _grace_watch(self, job: _Job, grace_s: float) -> None:
        await self._clock.sleep(grace_s)
        job.grace_timer = None
        self._hard_cancel(job)


__all__ = ["FAIL_FAST_TRIGGERS", "AsyncScheduler"]
