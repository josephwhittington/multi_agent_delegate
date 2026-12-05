"""Deterministic scheduler tests. Time only moves through ``FakeClock.advance``; worker progress is
controlled by asyncio events (see conftest.ScriptedWorker)."""

from __future__ import annotations

import asyncio

import pytest

from multi_agent_delegate.contracts import DelegateError, ErrorCode, Scheduler, SchedulerSpec
from multi_agent_delegate.contracts.errors import ErrorInfo
from multi_agent_delegate.contracts.models import (
    BatchRequest,
    Priority,
    ResourceEstimate,
    Status,
    TaskRequest,
    TaskResult,
    Timing,
)
from multi_agent_delegate.scheduling import AsyncScheduler, ResourcePool

from .conftest import Harness, assert_legal_history, estimator, req, settle


def batch(*tasks: TaskRequest, fail_fast: bool = False, batch_id: str = "b1") -> BatchRequest:
    return BatchRequest(batch_id=batch_id, tasks=tasks, fail_fast=fail_fast)


async def statuses(s: AsyncScheduler, ids: list[str]) -> list[Status]:
    return [(await s.wait(i)).status for i in ids]


# ------------------------------------------------------------------ spec acceptance tests


async def test_T01_cap_two_of_four(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2))
    h.worker.gate("a", "b", "c", "d")
    ids = [await s.submit(req(t)) for t in "abcd"]
    await settle()
    assert h.worker.active == {"a", "b"}
    assert s.pool.in_use == 2
    assert s.queued_count == 2
    h.worker.release("a")
    await settle()
    assert h.worker.active == {"b", "c"}
    h.worker.release("b", "c", "d")
    assert await statuses(s, ids) == [Status.SUCCEEDED] * 4
    assert h.worker.max_active == 2
    assert s.pool.in_use == 0


async def test_T02_cancel_queued_and_running(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2))
    h.worker.gate("a", "b", "c", "d")
    a, b, c, d = [await s.submit(req(t)) for t in "abcd"]
    await settle()
    assert h.worker.active == {"a", "b"}

    assert await s.cancel(c) is True  # queued: removed, never starts
    assert s.status(c).status is Status.CANCELLED  # type: ignore[union-attr]
    assert await s.cancel(a) is True  # running: token cancelled, worker unwinds
    res_a = await s.wait(a)
    assert res_a.status is Status.CANCELLED
    assert res_a.error is not None
    assert res_a.error.code is ErrorCode.CANCELLED
    assert res_a.job_id == a
    res_c = await s.wait(c)
    assert res_c.status is Status.CANCELLED
    assert res_c.job_id == c

    await settle()
    assert h.worker.active == {"b", "d"}  # sibling d took the freed slot
    assert "c" not in h.worker.calls
    assert h.worker.cancelled == ["a"]
    assert await s.cancel(a) is False  # already terminal
    h.worker.release("b", "d")
    assert await statuses(s, [b, d]) == [Status.SUCCEEDED, Status.SUCCEEDED]
    assert h.worker.active == set()  # no orphan work
    assert s.pool.in_use == 0
    assert s.pool.vram_in_use == 0


async def test_T02_stubborn_worker_is_hard_cancelled_after_grace(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1), cancel_grace_s=2.0)
    h.worker.gate("a", "b")
    h.worker.stubborn.add("a")
    a = await s.submit(req("a"))
    b = await s.submit(req("b"))
    await h.worker.started["a"].wait()
    await s.cancel(a)
    await settle()
    assert s.status(a).status is Status.RUNNING  # type: ignore[union-attr]
    assert s.pool.in_use == 1
    h.clock.advance(2.0)
    res = await s.wait(a)
    assert res.status is Status.CANCELLED
    assert "a" in h.worker.unwound  # the worker's finally ran: no orphan coroutine
    await h.worker.started["b"].wait()
    h.worker.release("b")
    assert (await s.wait(b)).status is Status.SUCCEEDED


async def test_T03_dag_ordering_and_blocking(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=4))
    h.worker.gate("A", "B", "D")
    ids = await s.submit_batch(batch(req("A"), req("B"), req("C", ("A", "B")), req("D")))
    _a, _b, c, _d = ids
    await settle()
    assert h.worker.active == {"A", "B", "D"}
    h.worker.release("A")
    await settle()
    assert "C" not in h.worker.calls
    assert s.status(c).status is Status.QUEUED  # type: ignore[union-attr]
    h.worker.release("B")
    assert (await s.wait(c)).status is Status.SUCCEEDED
    assert h.worker.calls.index("C") > max(h.worker.calls.index("A"), h.worker.calls.index("B"))
    h.worker.release("D")
    assert await statuses(s, ids) == [Status.SUCCEEDED] * 4


async def test_T03_failing_dependency_blocks_descendants_not_unrelated(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=4))
    h.worker.gate("B", "D")
    h.worker.outcomes["B"] = DelegateError(ErrorCode.BAD_OUTPUT, "unparseable")
    ids = await s.submit_batch(
        batch(req("A"), req("B"), req("C", ("A", "B")), req("D"), req("E", ("C",)), req("F", ("A",)))
    )
    a, b, c, d, e, f = ids
    await settle()
    h.worker.release("B")
    res_b = await s.wait(b)
    assert res_b.status is Status.FAILED
    assert res_b.error is not None
    assert res_b.error.code is ErrorCode.BAD_OUTPUT
    res_c = await s.wait(c)
    assert res_c.status is Status.BLOCKED
    assert res_c.error is not None
    assert res_c.error.code is ErrorCode.DEPENDENCY_FAILED
    assert "B" in res_c.error.safe_message
    res_e = await s.wait(e)  # transitively blocked
    assert res_e.status is Status.BLOCKED
    assert res_e.error is not None
    assert "C" in res_e.error.safe_message
    h.worker.release("D")
    assert await statuses(s, [a, d, f]) == [Status.SUCCEEDED] * 3  # unrelated work runs
    assert "C" not in h.worker.calls
    assert "E" not in h.worker.calls


@pytest.mark.parametrize(
    "tasks",
    [
        (req("a"), req("b"), req("a")),  # duplicate
        (req("a", ("c",)), req("b", ("a",)), req("c", ("b",))),  # cycle
        (req("a", ("nope",)),),  # missing dependency
    ],
    ids=["duplicate", "cycle", "missing"],
)
async def test_T04_duplicate_and_cyclic_rejected_before_any_work(h: Harness, tasks: tuple[TaskRequest, ...]) -> None:
    s = h.make()
    with pytest.raises(DelegateError) as ei:
        await s.submit_batch(BatchRequest(batch_id="b1", tasks=tasks))
    assert ei.value.code is ErrorCode.INVALID_INPUT
    await settle()
    assert h.worker.calls == []
    assert s.queued_count == 0
    assert s.running_count == 0
    assert s.status("job-1") is None


async def test_T14_expired_tasks_never_start(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.gate("blocker")
    blocker = await s.submit(req("blocker"))
    late = await s.submit(req("late", timeout_ms=1_000))
    await settle()
    h.clock.advance(0.999)
    await settle()
    assert s.status(late).status is Status.QUEUED  # type: ignore[union-attr]
    h.clock.advance(0.001)
    res = await s.wait(late)
    assert res.status is Status.EXPIRED
    assert res.error is not None
    assert res.error.code is ErrorCode.TIMEOUT
    assert res.job_id == late
    h.worker.release("blocker")
    assert (await s.wait(blocker)).status is Status.SUCCEEDED
    await settle()
    assert "late" not in h.worker.calls


async def test_T14_running_deadline_cancels_token_and_expires(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.gate("slow", "next")
    slow = await s.submit(req("slow", timeout_ms=2_000))
    nxt = await s.submit(req("next"))
    await h.worker.started["slow"].wait()
    h.clock.advance(2.0)
    res = await s.wait(slow)
    assert res.status is Status.EXPIRED
    assert res.error is not None
    assert res.error.code is ErrorCode.TIMEOUT
    assert h.worker.cancelled == ["slow"]
    await h.worker.started["next"].wait()  # the freed permit is reused
    h.worker.release("next")
    assert (await s.wait(nxt)).status is Status.SUCCEEDED


async def test_T14_lazy_deadlines_without_timers(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1), deadline_timers=False)
    h.worker.gate("a")
    a = await s.submit(req("a", timeout_ms=1_000))
    b = await s.submit(req("b", timeout_ms=1_000))
    await h.worker.started["a"].wait()
    h.clock.advance(5.0)
    await settle()
    assert s.status(b).status is Status.QUEUED  # type: ignore[union-attr]  # nothing fires lazily
    h.worker.release("a")  # result arrives after the deadline -> EXPIRED; b expires on dispatch
    assert (await s.wait(a)).status is Status.EXPIRED
    assert (await s.wait(b)).status is Status.EXPIRED
    assert "b" not in h.worker.calls


# ------------------------------------------------------------------ ordering and fairness


async def test_priority_order_then_fifo(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.gate("blocker")
    await s.submit(req("blocker"))
    ids = [
        await s.submit(req("low", priority=Priority.LOW)),
        await s.submit(req("n1")),
        await s.submit(req("high", priority=Priority.HIGH)),
        await s.submit(req("n2")),
    ]
    await settle()
    h.worker.release("blocker")
    await statuses(s, ids)
    assert h.worker.calls == ["blocker", "high", "n1", "n2", "low"]


@pytest.mark.parametrize(("waited", "first"), [(5.0, "high"), (20.0, "low"), (30.0, "low")])
async def test_aging_prevents_starvation(h: Harness, waited: float, first: str) -> None:
    s = h.make(SchedulerSpec(global_slots=1, aging_s=10.0))
    h.worker.gate("blocker")
    await s.submit(req("blocker"))
    low = await s.submit(req("low", priority=Priority.LOW))
    h.clock.advance(waited)
    high = await s.submit(req("high", priority=Priority.HIGH))
    h.worker.release("blocker")
    await statuses(s, [low, high])
    # waited 20 s: low aged two levels (0 + 2 == 2) and ties with high, so FIFO puts low first.
    assert h.worker.calls[1] == first


async def test_low_priority_not_starved_by_stream_of_high(h: Harness) -> None:
    """A continuous stream of HIGH jobs (each waits 10 s = one aging period before the slot frees)
    cannot starve a LOW job: after n rounds LOW has rank n, each fresh HIGH has rank 2 + 1 = 3, so
    LOW wins the tie on FIFO at round 3."""
    s = h.make(SchedulerSpec(global_slots=1, aging_s=10.0))
    h.worker.gate("h0", "starving")
    await s.submit(req("h0", priority=Priority.HIGH))
    starving = await s.submit(req("starving", priority=Priority.LOW))
    started_at_round = None
    for i in range(1, 8):
        h.worker.gate(f"h{i}")
        await s.submit(req(f"h{i}", priority=Priority.HIGH))
        h.clock.advance(10.0)
        h.worker.release(f"h{i - 1}")
        await settle()
        if "starving" in h.worker.calls:
            started_at_round = i
            break
    assert started_at_round == 3
    for t in list(h.worker.gates):
        h.worker.release(t)
    assert (await s.wait(starving)).status is Status.SUCCEEDED
    await settle()


async def test_warm_pool_preference_is_bounded(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2), warm_window_s=10.0)
    h.worker.gate("x1", "x2", "y1")
    await s.submit(req("x1", pool="x"))
    await settle()
    h.worker.gate("hold")
    await s.submit(req("hold", pool="z"))
    await settle()
    y1 = await s.submit(req("y1", pool="y"))
    x2 = await s.submit(req("x2", pool="x"))
    h.worker.release("hold")
    await settle()
    # x2 joins the warm pool x even though y1 was submitted first (y1 waited < warm window).
    assert "x2" in h.worker.calls
    assert "y1" not in h.worker.calls
    h.worker.release("x1", "x2", "y1")
    await statuses(s, [y1, x2])


async def test_warm_preference_expires_after_window(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2), warm_window_s=10.0)
    h.worker.gate("x1", "hold", "x2", "y1")
    await s.submit(req("x1", pool="x"))
    await s.submit(req("hold", pool="z"))
    await settle()
    y1 = await s.submit(req("y1", pool="y"))
    x2 = await s.submit(req("x2", pool="x"))
    h.clock.advance(10.0)
    h.worker.release("hold")
    await settle()
    assert "y1" in h.worker.calls
    assert "x2" not in h.worker.calls
    h.worker.release("x1", "x2", "y1")
    await statuses(s, [y1, x2])


# ------------------------------------------------------------------ resource caps


async def test_per_pool_cap_skips_only_that_pool(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=3), pool_caps={"a": 1})
    for t in ("a1", "a2", "b1", "b2"):
        h.worker.gate(t)
    ids = [await s.submit(req(t, pool=t[0])) for t in ("a1", "a2", "b1", "b2")]
    await settle()
    assert h.worker.active == {"a1", "b1", "b2"}
    h.worker.release("b1")
    await settle()
    assert "a2" not in h.worker.calls  # pool a still capped even with a free global slot
    h.worker.release("a1")
    await settle()
    assert "a2" in h.worker.calls
    h.worker.release("a2", "b2")
    await statuses(s, ids)
    assert h.worker.max_pool_active["a"] == 1
    assert h.worker.max_active <= 3


async def test_shared_vram_budget_across_pools(h: Harness) -> None:
    spec = SchedulerSpec(global_slots=4, vram_budget_bytes=12, vram_margin_bytes=2)
    s = h.make(spec)
    peaks: list[int] = []
    h.worker.on_start = lambda _r: peaks.append(s.pool.vram_in_use)
    for t in ("x1", "y1", "x2", "y2"):
        h.worker.gate(t)
    ids = [await s.submit(req(t, pool=t[0], vram=6)) for t in ("x1", "y1", "x2", "y2")]
    await settle()
    assert h.worker.active == {"x1"}  # two pools cannot sum beyond the shared budget
    for t in ("x1", "y1", "x2", "y2"):
        h.worker.release(t)
        await settle()
    await statuses(s, ids)
    assert max(peaks) <= 10
    assert h.worker.max_active == 1


async def test_pool_base_vram_counts_weights_once(h: Harness) -> None:
    spec = SchedulerSpec(global_slots=4, vram_budget_bytes=10, vram_margin_bytes=0)
    s = h.make(spec, pool_base_vram={"x": 4})
    for t in ("x1", "x2", "x3", "x4"):
        h.worker.gate(t)
    ids = [await s.submit(req(t, pool="x", vram=2)) for t in ("x1", "x2", "x3", "x4")]
    await settle()
    assert h.worker.active == {"x1", "x2", "x3"}
    assert s.pool.vram_in_use == 10
    h.worker.release("x1", "x2", "x3", "x4")
    await statuses(s, ids)


async def test_no_backfill_past_job_blocked_on_shared_vram(h: Harness) -> None:
    spec = SchedulerSpec(global_slots=4, vram_budget_bytes=10, vram_margin_bytes=0)
    s = h.make(spec)
    for t in ("small0", "big", "small1"):
        h.worker.gate(t)
    s0 = await s.submit(req("small0", pool="p", vram=4))
    big = await s.submit(req("big", pool="q", vram=8))
    s1 = await s.submit(req("small1", pool="r", vram=1))
    await settle()
    assert h.worker.active == {"small0"}  # small1 would fit but must not overtake big
    h.worker.release("small0")
    await settle()
    assert h.worker.active == {"big", "small1"}
    h.worker.release("big", "small1")
    await statuses(s, [s0, big, s1])


@pytest.mark.parametrize(
    ("kwargs", "request_"),
    [
        ({}, req("v", vram=11)),
        ({}, req("s", slots=3)),
        ({"pool_caps": {"p": 1}}, req("c", pool="p", slots=2)),
    ],
    ids=["vram", "global_slots", "pool_cap"],
)
async def test_never_fits_is_resource_exhausted(h: Harness, kwargs: dict[str, object], request_: TaskRequest) -> None:
    s = h.make(SchedulerSpec(global_slots=2, vram_budget_bytes=10, vram_margin_bytes=0), **kwargs)
    with pytest.raises(DelegateError) as ei:
        await s.submit(request_)
    assert ei.value.code is ErrorCode.RESOURCE_EXHAUSTED
    with pytest.raises(DelegateError) as ei2:
        await s.submit_batch(batch(req("fine"), request_.model_copy(update={"task_id": "bad"})))
    assert ei2.value.code is ErrorCode.RESOURCE_EXHAUSTED
    await settle()
    assert h.worker.calls == []
    assert s.queued_count == 0


async def test_max_queue_overloaded(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1, max_queue=2))
    h.worker.gate("run", "q1", "q2")
    ids = [await s.submit(req("run"))]
    await settle()
    ids += [await s.submit(req("q1")), await s.submit(req("q2"))]
    with pytest.raises(DelegateError) as ei:
        await s.submit(req("q3"))
    assert ei.value.code is ErrorCode.OVERLOADED
    with pytest.raises(DelegateError) as ei2:
        await s.submit_batch(batch(req("z")))
    assert ei2.value.code is ErrorCode.OVERLOADED
    h.worker.release("run", "q1", "q2")
    await statuses(s, ids)
    big = await s.submit_batch(batch(req("z1"), req("z2")))  # room again
    await statuses(s, big)


async def test_overload_hook_shrinks_and_restores_admission(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=3))
    s.pool.set_external_overload(True)
    for t in "abc":
        h.worker.gate(t)
    ids = [await s.submit(req(t)) for t in "abc"]
    await settle()
    assert h.worker.active == {"a"}
    s.pool.set_external_overload(False)  # listener re-dispatches immediately
    await settle()
    assert h.worker.active == {"a", "b", "c"}
    h.worker.release("a", "b", "c")
    await statuses(s, ids)


async def test_vram_pressure_hook(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=3, vram_budget_bytes=10, vram_margin_bytes=0))
    s.pool.report_pressure(external_vram_bytes=8)
    h.worker.gate("a", "b")
    ids = [await s.submit(req("a", vram=2)), await s.submit(req("b", vram=2))]
    await settle()
    assert h.worker.active == {"a"}
    s.pool.report_pressure(external_vram_bytes=0)
    await settle()
    assert h.worker.active == {"a", "b"}
    h.worker.release("a", "b")
    await statuses(s, ids)


# ------------------------------------------------------------------ fail_fast


async def test_fail_fast_cancels_not_yet_started_jobs(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2))
    h.worker.gate("a", "b")
    h.worker.outcomes["a"] = DelegateError(ErrorCode.VALIDATION_FAILED, "bad")
    ids = await s.submit_batch(batch(req("a"), req("b"), req("c"), req("d", ("a",)), fail_fast=True))
    a, b, c, d = ids
    await settle()
    h.worker.release("a")
    assert (await s.wait(a)).status is Status.FAILED
    res_c = await s.wait(c)
    assert res_c.status is Status.CANCELLED
    assert res_c.error is not None
    assert "fail_fast" in res_c.error.safe_message
    assert (await s.wait(d)).status is Status.BLOCKED  # descendants are blocked, not cancelled
    await settle()
    assert s.status(b).status is Status.RUNNING  # type: ignore[union-attr]  # running sibling untouched
    h.worker.release("b")
    assert (await s.wait(b)).status is Status.SUCCEEDED
    assert "c" not in h.worker.calls


async def test_without_fail_fast_siblings_run(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.outcomes["a"] = DelegateError(ErrorCode.VALIDATION_FAILED, "bad")
    ids = await s.submit_batch(batch(req("a"), req("b")))
    assert await statuses(s, ids) == [Status.FAILED, Status.SUCCEEDED]


# ------------------------------------------------------------------ worker outcomes


async def test_unknown_worker_exception_is_generic_provider_error(h: Harness) -> None:
    s = h.make()
    h.worker.outcomes["a"] = RuntimeError("secret=hunter2 at C:\\Users\\me\\file.py")
    res = await s.wait(await s.submit(req("a")))
    assert res.status is Status.FAILED
    assert res.error is not None
    assert res.error.code is ErrorCode.PROVIDER_ERROR
    assert "hunter2" not in res.error.safe_message
    assert "Users" not in res.error.safe_message


async def test_worker_raising_cancelled_on_its_own(h: Harness) -> None:
    s = h.make()
    h.worker.outcomes["a"] = DelegateError(ErrorCode.CANCELLED, "provider aborted")
    res = await s.wait(await s.submit(req("a")))
    assert res.status is Status.CANCELLED
    assert res.error is not None
    assert res.error.safe_message == "provider aborted"


def _result(task_id: str, status: Status, **kw: object) -> TaskResult:
    return TaskResult(task_id=task_id, status=status, timing=Timing(queue_ms=0, total_ms=5), **kw)


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (_result("a", Status.NEEDS_ESCALATION, escalation_reason="too hard"), Status.NEEDS_ESCALATION),
        (
            _result("a", Status.FAILED, error=ErrorInfo(code=ErrorCode.BAD_OUTPUT, retryable=True, safe_message="x")),
            Status.FAILED,
        ),
        (_result("a", Status.RUNNING), Status.FAILED),  # non-terminal: invalid
        (
            _result(
                "a",
                Status.BLOCKED,
                error=ErrorInfo(code=ErrorCode.DEPENDENCY_FAILED, retryable=False, safe_message="x"),
            ),
            Status.FAILED,  # BLOCKED is not reachable from RUNNING
        ),
    ],
)
async def test_worker_result_statuses(h: Harness, outcome: TaskResult, expected: Status) -> None:
    s = h.make()
    h.worker.outcomes["a"] = outcome
    job = await s.submit(req("a"))
    res = await s.wait(job)
    assert res.status is expected
    assert res.job_id == job
    assert_legal_history(s, job)


async def test_worker_returning_garbage_is_failed(h: Harness) -> None:
    s = h.make()
    h.worker.outcomes["a"] = lambda _r: "not a TaskResult"
    res = await s.wait(await s.submit(req("a")))
    assert res.status is Status.FAILED
    assert res.error is not None
    assert res.error.code is ErrorCode.PROVIDER_ERROR


async def test_result_carries_job_id_and_queue_time(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.gate("a")
    a = await s.submit(req("a"))
    b = await s.submit(req("b"))
    await settle()
    h.clock.advance(1.5)
    h.worker.release("a")
    res_b = await s.wait(b)
    assert res_b.job_id == b
    assert res_b.task_id == "b"
    assert res_b.timing.queue_ms == pytest.approx(1500.0)
    snap = s.status(b)
    assert snap is not None
    assert snap.started_at is not None
    assert snap.finished_at is not None
    assert snap.priority is Priority.NORMAL
    assert (await s.wait(a)).job_id == a


async def test_cancel_requested_but_worker_succeeds_is_cancelled(h: Harness) -> None:
    s = h.make()
    h.worker.gate("a")
    h.worker.stubborn.add("a")
    a = await s.submit(req("a"))
    await h.worker.started["a"].wait()
    await s.cancel(a)
    h.worker.release("a")
    res = await s.wait(a)
    assert res.status is Status.CANCELLED


async def test_expired_while_running_even_if_worker_hard_cancelled(h: Harness) -> None:
    s = h.make(cancel_grace_s=1.0)
    h.worker.gate("a")
    h.worker.stubborn.add("a")
    a = await s.submit(req("a", timeout_ms=1_000))
    await h.worker.started["a"].wait()
    h.clock.advance(1.0)
    await settle()
    h.clock.advance(1.0)
    res = await s.wait(a)
    assert res.status is Status.EXPIRED
    assert res.error is not None
    assert res.error.code is ErrorCode.TIMEOUT


# ------------------------------------------------------------------ lifecycle and API surface


async def test_shutdown_releases_permits_and_cancels_everything(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2, vram_budget_bytes=100, vram_margin_bytes=0))
    h.worker.gate("a", "b", "c")
    h.worker.stubborn.add("b")  # even a worker that ignores its token is stopped
    ids = [await s.submit(req(t, vram=10)) for t in "abc"]
    await settle()
    assert s.pool.in_use == 2
    assert s.pool.vram_in_use == 20
    await s.shutdown()
    assert await statuses(s, ids) == [Status.CANCELLED] * 3
    assert s.pool.in_use == 0
    assert s.pool.vram_in_use == 0
    assert s.pool.live_reservations == 0
    assert h.worker.active == set()
    assert "c" not in h.worker.calls
    with pytest.raises(DelegateError) as ei:
        await s.submit(req("late"))
    assert ei.value.code is ErrorCode.OVERLOADED
    await s.shutdown()  # idempotent


async def test_shutdown_before_runner_first_step(h: Harness) -> None:
    s = h.make()
    a = await s.submit(req("a"))  # dispatched, runner task created but not yet stepped
    await s.shutdown()
    res = await s.wait(a)
    assert res.status is Status.CANCELLED
    assert h.worker.calls == []
    assert s.pool.in_use == 0


async def test_foreign_runner_cancellation_still_finalises(h: Harness) -> None:
    s = h.make()
    h.worker.gate("a")
    a = await s.submit(req("a"))
    await h.worker.started["a"].wait()
    runner = s._jobs[a].runner
    assert runner is not None
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner
    res = await s.wait(a)
    assert res.status is Status.CANCELLED
    assert s.pool.in_use == 0


async def test_status_transitions_are_legal(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=1))
    h.worker.gate("run")
    h.worker.outcomes["fail"] = DelegateError(ErrorCode.BAD_OUTPUT, "x")
    run = await s.submit(req("run"))
    ids = await s.submit_batch(batch(req("fail"), req("child", ("fail",)), req("ok"), req("late", timeout_ms=100)))
    queued_cancel = await s.submit(req("qc"))
    await s.cancel(queued_cancel)
    h.clock.advance(0.1)
    await settle()
    h.worker.release("run")
    await statuses(s, [run, *ids, queued_cancel])
    seen = set()
    for job_id in [run, *ids, queued_cancel]:
        assert_legal_history(s, job_id)
        seen.add(s.transitions(job_id)[-1])
    assert seen == {Status.SUCCEEDED, Status.FAILED, Status.BLOCKED, Status.EXPIRED, Status.CANCELLED}
    assert s.transitions(run) == (Status.QUEUED, Status.PREPARING, Status.RUNNING, Status.SUCCEEDED)
    assert s.transitions("nope") == ()


async def test_unknown_ids(h: Harness) -> None:
    s = h.make()
    assert s.status("nope") is None
    assert await s.cancel("nope") is False
    with pytest.raises(DelegateError) as ei:
        await s.wait("nope")
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_single_submit_dependencies(h: Harness) -> None:
    s = h.make(SchedulerSpec(global_slots=2))
    h.worker.gate("a")
    a = await s.submit(req("a"), batch_id="g")
    b = await s.submit(req("b", ("a",)), batch_id="g")
    await settle()
    assert "b" not in h.worker.calls
    h.worker.release("a")
    assert (await s.wait(b)).status is Status.SUCCEEDED
    with pytest.raises(DelegateError) as ei:
        await s.submit(req("c", ("ghost",)), batch_id="g")
    assert ei.value.code is ErrorCode.INVALID_INPUT
    h.worker.outcomes["f"] = DelegateError(ErrorCode.BAD_OUTPUT, "x")
    f = await s.submit(req("f"))
    await s.wait(f)
    blocked = await s.submit(req("after", ("f",)))
    res = await s.wait(blocked)
    assert res.status is Status.BLOCKED
    assert "after" not in h.worker.calls
    assert (await s.wait(a)).status is Status.SUCCEEDED


async def test_active_batch_id_cannot_be_reused(h: Harness) -> None:
    s = h.make()
    h.worker.gate("a")
    ids = await s.submit_batch(batch(req("a")))
    with pytest.raises(DelegateError) as ei:
        await s.submit_batch(batch(req("a")))
    assert ei.value.code is ErrorCode.INVALID_INPUT
    h.worker.release("a")
    await statuses(s, ids)
    again = await s.submit_batch(batch(req("x")))
    await statuses(s, again)


async def test_estimator_errors(h: Harness) -> None:
    def broken(_r: TaskRequest) -> ResourceEstimate:
        raise ValueError("boom with secret")

    def refusing(_r: TaskRequest) -> ResourceEstimate:
        raise DelegateError(ErrorCode.MODEL_UNAVAILABLE, "no model")

    s = AsyncScheduler(h.worker, broken, SchedulerSpec(), h.clock)
    h.schedulers.append(s)
    with pytest.raises(DelegateError) as ei:
        await s.submit(req("a"))
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert "secret" not in ei.value.safe_message
    s2 = AsyncScheduler(h.worker, refusing, SchedulerSpec(), h.clock)
    h.schedulers.append(s2)
    with pytest.raises(DelegateError) as ei2:
        await s2.submit(req("a"))
    assert ei2.value.code is ErrorCode.MODEL_UNAVAILABLE


async def test_id_factory(h: Harness) -> None:
    s = h.make(id_factory=lambda: "fixed")
    assert await s.submit(req("a")) == "fixed"
    await s.wait("fixed")
    with pytest.raises(DelegateError) as ei:
        await s.submit(req("b"))
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_finished_jobs_are_pruned(h: Harness) -> None:
    s = h.make(max_retained=2)
    first = await s.submit_batch(batch(req("a"), batch_id="old"))
    await statuses(s, first)
    later = [await s.submit(req(t)) for t in "bcd"]
    await statuses(s, later[:2])
    await s.wait(later[2])
    assert s.status(first[0]) is None
    assert s.status(later[2]) is not None
    again = await s.submit_batch(batch(req("a"), batch_id="old"))
    await statuses(s, again)


async def test_protocol_conformance_and_constructor_checks(h: Harness) -> None:
    s = h.make()
    assert isinstance(s, Scheduler)
    with pytest.raises(ValueError, match="either pool"):
        AsyncScheduler(h.worker, estimator, SchedulerSpec(), h.clock, {"a": 1}, pool=ResourcePool(SchedulerSpec()))
    shared = ResourcePool(SchedulerSpec(global_slots=1))
    s2 = AsyncScheduler(h.worker, estimator, SchedulerSpec(), h.clock, pool=shared)
    h.schedulers.append(s2)
    assert s2.pool is shared
