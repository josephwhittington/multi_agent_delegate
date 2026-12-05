"""Batches (T13), transient retries and deadlines (T14), cancellation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    CancellationToken,
    DelegateError,
    ErrorCode,
    LimitsSpec,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider, FakeReply, FakeValidator
from multi_agent_delegate.contracts.models import (
    BatchRequest,
    ContextBundle,
    ModelCapabilities,
    ModelProfile,
    Status,
    TaskOutput,
    TaskRequest,
    TaskType,
    ValidationReport,
)
from multi_agent_delegate.service.app import RETRY_BASE_S

from .conftest import Factory, Harness, MutableRegistry, make_request, smart_reply, valid_text

WS = (WorkspaceSpec(id="ws", root="C:/work/ws"),)


async def _spin_until(cond: Any, limit: int = 200) -> None:
    for _ in range(limit):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


# ------------------------------------------------------------------ T13 batches


async def test_T13_batch_preserves_order_ids_evidence_and_independent_status(make_service: Factory) -> None:
    h = make_service()
    batch = BatchRequest(
        batch_id="b1",
        tasks=(
            make_request(TaskType.SUMMARIZE, "a"),
            make_request(TaskType.REVIEW_CODE, "b", prompt="FAILME please"),
            make_request(TaskType.CLASSIFY, "c", dependency_ids=("b",)),
            make_request(TaskType.EXPLAIN_CODE, "d", dependency_ids=("a",)),
            make_request(TaskType.EXTRACT, "e", workspace_id="nope"),
            make_request(TaskType.ANALYZE_LOGS, "f", relative_paths=("README.md",)),
        ),
    )
    result = await h.service.execute_batch(batch)
    assert result.batch_id == "b1"
    assert [r.task_id for r in result.results] == ["a", "b", "c", "d", "e", "f"]
    assert [r.job_id for r in result.results] == [f"job-{i}" for i in range(1, 7)]
    assert [r.status for r in result.results] == [
        Status.SUCCEEDED,
        Status.NEEDS_ESCALATION,
        Status.BLOCKED,
        Status.SUCCEEDED,
        Status.FAILED,
        Status.SUCCEEDED,
    ]
    a, b, c, d, e, f = result.results
    assert a.output is not None
    assert a.output.kind == "summary"
    assert d.output is not None
    assert d.output.kind == "explanation"
    assert [ev.path for ev in a.evidence] == ["src/app.py"]
    assert [ev.path for ev in f.evidence] == ["README.md"]
    assert b.escalation_reason
    assert c.error is not None
    assert c.error.code is ErrorCode.DEPENDENCY_FAILED
    assert e.error is not None
    assert e.error.code is ErrorCode.ACCESS_DENIED
    m = result.metrics
    assert m.total == 6
    assert m.by_status == {
        Status.SUCCEEDED: 3,
        Status.NEEDS_ESCALATION: 1,
        Status.BLOCKED: 1,
        Status.FAILED: 1,
    }
    assert m.input_tokens == 3 * 10 + 4 * 10  # three successes + four escalation attempts
    assert m.cache_hits == 0
    # every job, including blocked and failed ones, is recorded with its terminal status and batch id
    for r in result.results:
        rec = h.store.jobs[r.job_id or ""]
        assert rec.status is r.status
        assert rec.batch_id == "b1"
        assert rec.task_id == r.task_id
    assert len(h.store.samples) == 6


async def test_T13_batch_wall_time_and_cache_hits(make_service: Factory) -> None:
    h = make_service()
    await h.service.execute(make_request())
    start = h.clock.monotonic()
    result = await h.service.execute_batch(
        BatchRequest(batch_id="b2", tasks=(make_request(task_id="x"), make_request(task_id="y", prompt="other")))
    )
    assert result.metrics.cache_hits == 1
    assert [r.cache_hit for r in result.results] == [True, False]
    assert result.metrics.wall_ms == pytest.approx((h.clock.monotonic() - start) * 1000)
    assert result.metrics.sum_task_ms >= 0


async def test_T13_invalid_graph_rejected_before_inference(make_service: Factory) -> None:
    h = make_service()
    batch = BatchRequest(batch_id="b3", tasks=(make_request(task_id="a", dependency_ids=("ghost",)),))
    with pytest.raises(DelegateError) as ei:
        await h.service.execute_batch(batch)
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert h.provider.calls == []
    assert h.store.jobs == {}


async def test_T13_batch_token_totals_stay_null_when_unknown(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(
        clock, default=FakeReply(text=valid_text("summary"), input_tokens=None, output_tokens=None, generation_ms=None)
    )
    h = make_service(clock=clock, providers=[p])
    result = await h.service.execute_batch(
        BatchRequest(batch_id="b4", tasks=(make_request(task_id="a"), make_request(task_id="b", prompt="p2")))
    )
    assert result.metrics.input_tokens is None
    assert result.metrics.output_tokens is None
    for r in result.results:
        assert r.usage.input_tokens is None
        assert r.usage.output_tokens is None
        assert r.timing.generation_ms is None
    for s in h.store.samples:
        assert s.input_tokens is None
        assert s.output_tokens is None
        assert s.tokens_per_s is None
        assert s.generation_ms is None


# ------------------------------------------------------------------ T14 transient retry / deadline


def _overloaded() -> FakeReply:
    return FakeReply(error=DelegateError(ErrorCode.OVERLOADED, "503"))


async def test_T14_overloaded_once_retried_after_jittered_backoff(make_service: Factory) -> None:
    h = make_service(seed=7)
    h.provider.script("fake-small", _overloaded(), FakeReply(text=valid_text("summary")))
    t0 = h.clock.monotonic()
    result = await h.service.execute(make_request())
    elapsed = h.clock.monotonic() - t0
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2
    assert RETRY_BASE_S <= elapsed < 2 * RETRY_BASE_S + 0.01
    assert any("retried after OVERLOADED" in w for w in result.warnings)


async def test_T14_jitter_is_seeded_and_deterministic(make_service: Factory) -> None:
    delays = []
    for _ in range(2):
        h = make_service(seed=3)
        h.provider.script("fake-small", _overloaded(), FakeReply(text=valid_text("summary")))
        t0 = h.clock.monotonic()
        await h.service.execute(make_request())
        delays.append(h.clock.monotonic() - t0)
    assert delays[0] == delays[1]


async def test_T14_overloaded_twice_fails_retryable_and_bounded(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", _overloaded(), _overloaded(), _overloaded())
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.OVERLOADED
    assert result.error.retryable
    assert result.attempts == 2
    assert len(h.provider.calls) == 2
    assert h.store.jobs["job-1"].error_code == "OVERLOADED"


async def test_T14_no_retry_that_would_start_after_deadline(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(delay_s=0.3, error=DelegateError(ErrorCode.OVERLOADED, "503")))
    result = await h.service.execute(make_request(timeout_ms=600))
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.OVERLOADED
    assert result.attempts == 1
    assert len(h.provider.calls) == 1
    assert any("after the deadline" in w for w in result.warnings)


async def test_T14_provider_timeout_before_deadline_is_retried(make_service: Factory) -> None:
    h = make_service()
    h.provider.script(
        "fake-small",
        FakeReply(error=DelegateError(ErrorCode.TIMEOUT, "read timeout")),
        FakeReply(text=valid_text("summary")),
    )
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2


async def test_T14_non_retryable_instance_not_retried(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(error=DelegateError(ErrorCode.PROVIDER_ERROR, "404", retryable=False)))
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.attempts == 1


async def test_T14_generation_past_deadline_expires(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(text=valid_text("summary"), delay_s=5.0))
    result = await h.service.execute(make_request(timeout_ms=1000))
    assert result.status is Status.EXPIRED
    assert result.error is not None
    assert result.error.code is ErrorCode.TIMEOUT
    assert result.attempts == 1
    assert h.store.cache == {}


async def test_T14_deadline_timer_cancels_inflight_generation(make_service: Factory) -> None:
    clock = FakeClock(auto_advance=False)
    p = FakeProvider(clock, default=FakeReply(text=valid_text("summary"), delay_s=60.0))
    fired: list[float] = []

    async def instant_timer(seconds: float) -> None:
        fired.append(seconds)

    h = make_service(clock=clock, providers=[p], deadline_timer=instant_timer)
    result = await h.service.execute(make_request(timeout_ms=5000))
    assert result.status is Status.EXPIRED
    assert result.error is not None
    assert result.error.code is ErrorCode.TIMEOUT
    assert not result.error.retryable
    assert fired == [pytest.approx(5.0)]
    assert result.attempts == 1


async def test_T14_queue_time_counts_against_deadline(make_service: Factory) -> None:
    """A job whose deadline passed while it was queued never calls the provider."""
    h = make_service()
    req = make_request(timeout_ms=100)
    real_work = h.service._work

    async def slow_queue(request: TaskRequest, token: CancellationToken) -> Any:
        h.clock.advance(1.0)
        return await real_work(request, token)

    h.schedulers[0]._worker = slow_queue  # type: ignore[assignment]
    result = await h.service.execute(req)
    assert result.status is Status.EXPIRED
    assert h.provider.calls == []
    assert result.timing.queue_ms == pytest.approx(1000.0)


async def test_max_retries_zero_disables_transient_retry(make_service: Factory) -> None:
    h = make_service(config=AppConfig(workspaces=WS, limits=LimitsSpec(max_retries=0)))
    h.provider.script("fake-small", _overloaded())
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.attempts == 1


# ------------------------------------------------------------------ cancellation


async def _start(h: Harness, req: TaskRequest) -> asyncio.Task[Any]:
    task = asyncio.ensure_future(h.service.execute(req))
    await _spin_until(lambda: h.service.status("job-1") is not None)
    return task


async def test_cancel_during_generation(make_service: Factory) -> None:
    clock = FakeClock(auto_advance=False)
    p = FakeProvider(clock, default=FakeReply(text=valid_text("summary"), delay_s=30.0))
    h = make_service(clock=clock, providers=[p])
    task = await _start(h, make_request())
    await _spin_until(lambda: p.active == 1)
    assert await h.service.cancel("job-1")
    result = await task
    assert result.status is Status.CANCELLED
    assert result.error is not None
    assert result.error.code is ErrorCode.CANCELLED
    assert result.attempts == 1
    assert h.store.jobs["job-1"].status is Status.CANCELLED
    assert h.store.samples[-1].status is Status.CANCELLED
    assert h.store.cache == {}
    assert await h.service.cancel("job-1") is False


async def test_cancel_during_validation(make_service: Factory) -> None:
    h: Harness

    class CancellingValidator(FakeValidator):
        async def validate(
            self, request: TaskRequest, candidate: TaskOutput, context: ContextBundle, cancellation: CancellationToken
        ) -> ValidationReport:
            assert await h.service.cancel("job-1")
            await asyncio.sleep(0)
            cancellation.raise_if_cancelled()
            raise AssertionError("unreachable")

    h = make_service(validator=CancellingValidator())
    result = await h.service.execute(make_request())
    assert result.status is Status.CANCELLED
    assert h.store.jobs["job-1"].status is Status.CANCELLED
    assert h.store.cache == {}
    assert result.output is None


async def test_cancel_during_backoff(make_service: Factory) -> None:
    clock = FakeClock(auto_advance=False)
    p = FakeProvider(clock, default=FakeReply(text=valid_text("summary")))
    p.script("fake-small", _overloaded())
    h = make_service(clock=clock, providers=[p])
    task = await _start(h, make_request())
    await _spin_until(lambda: len(p.calls) == 1 and p.active == 0)
    for _ in range(5):
        await asyncio.sleep(0)
    assert await h.service.cancel("job-1")
    result = await task
    assert result.status is Status.CANCELLED
    assert len(p.calls) == 1


async def test_cancel_unknown_job(make_service: Factory) -> None:
    h = make_service()
    assert await h.service.cancel("nope") is False
    assert h.service.status("nope") is None


async def test_pre_cancelled_token_never_calls_provider(make_service: Factory) -> None:
    h = make_service()
    token = CancellationToken()
    token.cancel("stop")
    result = await h.service._work(make_request(), token)
    assert result.status is Status.CANCELLED
    assert h.provider.calls == []


# ------------------------------------------------------------------ other service API


async def test_status_list_models_metrics_health_and_close(make_service: Factory) -> None:
    h = make_service()
    await h.service.execute(make_request())
    snap = h.service.status("job-1")
    assert snap is not None
    assert snap.status is Status.SUCCEEDED
    models = await h.service.list_models()
    assert [m.model_id for m in models] == ["fake-small", "fake-large"]
    from multi_agent_delegate.contracts.models import MetricsQuery

    summary = await h.service.metrics(MetricsQuery())
    assert summary.jobs == 1
    assert summary.succeeded == 1
    health = await h.service.health()
    assert [x.provider_id for x in health] == ["fake"]
    assert health[0].healthy
    await h.service.aclose()
    await h.service.aclose()
    assert h.store.closed


async def test_unhealthy_provider_excluded_after_health_check(make_service: Factory) -> None:
    clock = FakeClock()
    down = FakeProvider(
        clock,
        provider_id="down",
        healthy=False,
        default=smart_reply,
        models=[
            ModelProfile(
                provider_id="down",
                model_id="m0",
                digest="sha256:" + "1" * 64,
                rank=-1,
                capabilities=ModelCapabilities(structured_output=True),
            )
        ],
    )
    up = FakeProvider(clock, default=smart_reply)
    h = make_service(clock=clock, providers=[down, up])
    await h.service.health()
    result = await h.service.execute(make_request())
    assert result.provider_id == "fake"
    assert down.calls == []


async def test_health_check_error_reports_unhealthy(make_service: Factory) -> None:
    clock = FakeClock()

    class Flaky(FakeProvider):
        async def health(self) -> Any:
            raise DelegateError(ErrorCode.PROVIDER_ERROR, "connection refused")

    h = make_service(clock=clock, providers=[Flaky(clock, default=smart_reply)])
    [hl] = await h.service.health()
    assert not hl.healthy
    assert "connection refused" in hl.detail
    result = await h.service.execute(make_request())
    assert result.error is not None
    assert result.error.code is ErrorCode.MODEL_UNAVAILABLE


def test_resource_estimate(make_service: Factory) -> None:
    clock = FakeClock()
    small = ModelProfile(
        provider_id="fake",
        model_id="s",
        rank=0,
        estimated_kv_bytes_per_token=100,
        capabilities=ModelCapabilities(max_context_tokens=2048),
    )
    large = ModelProfile(
        provider_id="fake",
        model_id="l",
        rank=1,
        estimated_kv_bytes_per_token=300,
        capabilities=ModelCapabilities(max_context_tokens=16384),
    )
    h = make_service(clock=clock, providers=[FakeProvider(clock, models=[small, large])])
    est = h.service._estimate(make_request(context_tokens=4096))
    assert est.pool == "fake/s"
    assert est.slots == 1
    assert est.vram_bytes == 300 * 4096  # max over the promotion chain, context clamped per model
    unknown = make_service(
        clock=clock,
        providers=[FakeProvider(clock, models=[small.model_copy(update={"estimated_kv_bytes_per_token": None})])],
    )
    assert unknown.service._estimate(make_request()).vram_bytes == 0
    denied = make_service(clock=clock, registry=MutableRegistry([]))
    assert denied.service._estimate(make_request()).pool == "unroutable"
