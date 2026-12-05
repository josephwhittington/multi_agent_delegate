"""Randomised end-to-end scheduler runs: caps are never exceeded, every job terminates through legal
transitions, and every permit is returned."""

from __future__ import annotations

import asyncio
from collections import defaultdict

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode, SchedulerSpec
from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.contracts.models import BatchRequest, Priority, Status, TaskRequest, TaskResult
from multi_agent_delegate.scheduling import AsyncScheduler

from .conftest import Harness, assert_legal_history, estimator, ok_result, req

POOLS = ("a", "b", "c")

job_st = st.fixed_dictionaries(
    {
        "pool": st.sampled_from(POOLS),
        "vram": st.integers(min_value=0, max_value=4),
        "priority": st.sampled_from(list(Priority)),
        "steps": st.integers(min_value=0, max_value=4),
        "outcome": st.sampled_from(["ok", "ok", "fail", "raise"]),
        "deps": st.lists(st.integers(min_value=0, max_value=20), max_size=2),
    }
)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    jobs=st.lists(job_st, min_size=1, max_size=12),
    global_slots=st.integers(min_value=1, max_value=3),
    caps=st.tuples(*(st.integers(min_value=1, max_value=2) for _ in POOLS)),
    cancels=st.lists(st.tuples(st.integers(min_value=0, max_value=30), st.integers(min_value=0, max_value=11))),
    fail_fast=st.booleans(),
)
def test_property_random_runs_respect_caps_and_release_everything(
    jobs: list[dict[str, object]],
    global_slots: int,
    caps: tuple[int, ...],
    cancels: list[tuple[int, int]],
    fail_fast: bool,
) -> None:
    asyncio.run(_run_random(jobs, global_slots, dict(zip(POOLS, caps, strict=True)), cancels, fail_fast))


async def _run_random(
    jobs: list[dict[str, object]],
    global_slots: int,
    caps: dict[str, int],
    cancels: list[tuple[int, int]],
    fail_fast: bool,
) -> None:
    clock = FakeClock(auto_advance=False)
    spec = SchedulerSpec(global_slots=global_slots, vram_budget_bytes=8, vram_margin_bytes=0)
    base = {"c": 2}
    active: defaultdict[str, int] = defaultdict(int)
    violations: list[str] = []
    sched: AsyncScheduler | None = None

    async def worker(request: TaskRequest, token: CancellationToken) -> TaskResult:
        assert sched is not None
        pool = request.metadata["pool"]
        active[pool] += 1
        p = sched.pool
        if not (0 <= p.in_use <= global_slots):
            violations.append(f"global {p.in_use}")
        if active[pool] > caps[pool] or p.pool_in_use(pool) > caps[pool]:
            violations.append(f"pool {pool}")
        if not (0 <= p.vram_in_use <= 8):
            violations.append(f"vram {p.vram_in_use}")
        if sum(active.values()) > global_slots:
            violations.append("worker concurrency")
        try:
            for _ in range(int(request.metadata["steps"])):
                await asyncio.sleep(0)
                token.raise_if_cancelled()
            outcome = request.metadata["outcome"]
            if outcome == "fail":
                raise DelegateError(ErrorCode.BAD_OUTPUT, "bad")
            if outcome == "raise":
                raise KeyError("boom")
            return ok_result(request)
        finally:
            active[pool] -= 1

    sched = AsyncScheduler(worker, estimator, spec, clock, caps, pool_base_vram=base)
    tasks: list[TaskRequest] = []
    for i, j in enumerate(jobs):
        deps = tuple(sorted({f"t{d}" for d in j["deps"] if d < i}))  # type: ignore[attr-defined]
        r = req(
            f"t{i}",
            deps,
            pool=str(j["pool"]),
            vram=int(j["vram"]),  # type: ignore[call-overload]
            priority=j["priority"],  # type: ignore[arg-type]
        )
        md = {**r.metadata, "steps": str(j["steps"]), "outcome": str(j["outcome"])}
        tasks.append(r.model_copy(update={"metadata": md}))
    ids = await sched.submit_batch(BatchRequest(batch_id="rand", tasks=tuple(tasks), fail_fast=fail_fast))

    for _round in range(40):
        for at, which in cancels:
            if at == _round:
                await sched.cancel(ids[which % len(ids)])
        await asyncio.sleep(0)

    results = await asyncio.gather(*(sched.wait(i) for i in ids))
    assert violations == []
    for jid, res in zip(ids, results, strict=True):
        assert res.job_id == jid
        assert res.status.terminal
        assert_legal_history(sched, jid)
    assert sched.pool.in_use == 0
    assert sched.pool.vram_in_use == 0
    assert sched.pool.live_reservations == 0
    await sched.shutdown()
    assert sum(active.values()) == 0


async def test_illegal_transition_guard(h: Harness) -> None:
    s = h.make()
    job_id = await s.submit(req("a"))
    await s.wait(job_id)
    with pytest.raises(RuntimeError, match="illegal status transition"):
        s._set_status(s._jobs[job_id], Status.RUNNING)
