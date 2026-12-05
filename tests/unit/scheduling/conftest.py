"""Private fixtures for scheduler tests: a scripted worker whose progress the test controls with
asyncio events, request builders and a harness that asserts no permit leaks after every test."""

from __future__ import annotations

import asyncio
import itertools
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode, SchedulerSpec
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.contracts.models import (
    STATUS_TRANSITIONS,
    Priority,
    ResourceEstimate,
    Status,
    TaskRequest,
    TaskResult,
    TaskType,
    TextOutput,
    Timing,
)
from multi_agent_delegate.scheduling import AsyncScheduler


def req(
    task_id: str,
    deps: tuple[str, ...] = (),
    *,
    priority: Priority = Priority.NORMAL,
    timeout_ms: int = 600_000,
    pool: str = "ollama/m",
    vram: int = 0,
    slots: int = 1,
) -> TaskRequest:
    return TaskRequest(
        task_id=task_id,
        task_type=TaskType.SUMMARIZE,
        prompt="do it",
        workspace_id="ws",
        dependency_ids=deps,
        priority=priority,
        timeout_ms=timeout_ms,
        metadata={"pool": pool, "vram": str(vram), "slots": str(slots)},
    )


def estimator(request: TaskRequest) -> ResourceEstimate:
    md = request.metadata
    return ResourceEstimate(pool=md["pool"], vram_bytes=int(md["vram"]), slots=int(md["slots"]))


def ok_result(request: TaskRequest) -> TaskResult:
    return TaskResult(
        task_id=request.task_id,
        status=Status.SUCCEEDED,
        output=TextOutput(text="ok"),
        timing=Timing(queue_ms=0, total_ms=1),
    )


async def settle(rounds: int = 50) -> None:
    """Let every runnable task progress until the loop is quiescent (no real time passes)."""
    for _ in range(rounds):
        await asyncio.sleep(0)


Outcome = BaseException | TaskResult | Callable[[TaskRequest], Any]


class ScriptedWorker:
    """Fake worker. Ungated tasks finish on the next loop turn; gated ones wait for ``release``.
    Cooperative tasks raise CANCELLED when their token fires; ``stubborn`` ones ignore it."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.gates: dict[str, asyncio.Event] = {}
        self.outcomes: dict[str, Outcome] = {}
        self.stubborn: set[str] = set()
        self.cancelled: list[str] = []
        self.unwound: list[str] = []
        self.active: set[str] = set()
        self.max_active = 0
        self.pool_active: defaultdict[str, int] = defaultdict(int)
        self.max_pool_active: defaultdict[str, int] = defaultdict(int)
        self.on_start: Callable[[TaskRequest], None] | None = None

    def gate(self, *task_ids: str) -> None:
        for t in task_ids:
            self.gates[t] = asyncio.Event()

    def release(self, *task_ids: str) -> None:
        for t in task_ids:
            self.gates[t].set()

    async def __call__(self, request: TaskRequest, token: CancellationToken) -> TaskResult:
        tid = request.task_id
        pool = request.metadata["pool"]
        self.calls.append(tid)
        self.active.add(tid)
        self.max_active = max(self.max_active, len(self.active))
        self.pool_active[pool] += 1
        self.max_pool_active[pool] = max(self.max_pool_active[pool], self.pool_active[pool])
        if self.on_start is not None:
            self.on_start(request)
        self.started[tid].set()
        try:
            gate = self.gates.get(tid)
            if gate is None:
                await asyncio.sleep(0)
            elif tid in self.stubborn:
                await gate.wait()
            else:
                gate_wait = asyncio.ensure_future(gate.wait())
                tok_wait = asyncio.ensure_future(token.wait())
                try:
                    await asyncio.wait({gate_wait, tok_wait}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    gate_wait.cancel()
                    tok_wait.cancel()
            if token.cancelled and tid not in self.stubborn:
                self.cancelled.append(tid)
                raise DelegateError(ErrorCode.CANCELLED, "worker observed cancellation")
            outcome = self.outcomes.get(tid)
            if isinstance(outcome, BaseException):
                raise outcome
            if isinstance(outcome, TaskResult):
                return outcome
            if outcome is not None:
                return outcome(request)  # type: ignore[no-any-return]
            return ok_result(request)
        finally:
            self.active.discard(tid)
            self.pool_active[pool] -= 1
            self.unwound.append(tid)


class Harness:
    def __init__(self) -> None:
        self.clock = FakeClock(auto_advance=False)
        self.worker = ScriptedWorker()
        self.schedulers: list[AsyncScheduler] = []

    def make(self, spec: SchedulerSpec | None = None, **kw: Any) -> AsyncScheduler:
        sched = AsyncScheduler(self.worker, estimator, spec or SchedulerSpec(), self.clock, **kw)
        self.schedulers.append(sched)
        return sched


def assert_legal_history(sched: AsyncScheduler, job_id: str) -> None:
    hist = sched.transitions(job_id)
    assert hist[0] is Status.QUEUED
    for a, b in itertools.pairwise(hist):
        assert b in STATUS_TRANSITIONS[a], f"{a} -> {b}"


@pytest.fixture
async def h() -> AsyncIterator[Harness]:
    harness = Harness()
    yield harness
    for sched in harness.schedulers:
        jobs = list(sched._jobs.values())
        if all(j.status.terminal for j in jobs):
            # Strong leak check: everything finished on its own, nothing may still be held.
            assert sched.pool.in_use == 0
            assert sched.pool.vram_in_use == 0
            assert sched.pool.live_reservations == 0
        for j in jobs:
            assert_legal_history(sched, j.job_id)
        await sched.shutdown()
        assert sched.pool.in_use == 0
        assert sched.pool.vram_in_use == 0
        assert sched.pool.live_reservations == 0
        assert sched.running_count == 0
        assert sched.queued_count == 0
