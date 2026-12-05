"""The fakes must honour the protocols they stand in for, so streams can trust them."""

from __future__ import annotations

import asyncio

import pytest

from multi_agent_delegate.contracts import (
    CancellationToken,
    ContextBuilder,
    DelegateError,
    DelegateService,
    ErrorCode,
    Provider,
    Scheduler,
    Store,
    StreamingProvider,
    Validator,
)
from multi_agent_delegate.contracts.fakes import (
    FakeClock,
    FakeContextBuilder,
    FakeDelegateService,
    FakeProvider,
    FakeReply,
    FakeScheduler,
    FakeStore,
    FakeValidator,
)
from multi_agent_delegate.contracts.models import (
    BatchRequest,
    CacheKey,
    ChatMessage,
    InferenceRequest,
    MetricSample,
    MetricsQuery,
    Status,
    TaskRequest,
    TaskResult,
    TaskType,
    TextOutput,
    Timing,
)

H = "0" * 64


def inf(model: str = "fake-small") -> InferenceRequest:
    return InferenceRequest(
        model_id=model,
        messages=(ChatMessage(role="user", content="hi"),),
        context_tokens=2048,
        max_output_tokens=64,
        correlation_id="c1",
    )


def req(task_id: str = "t1", **kw: object) -> TaskRequest:
    base: dict[str, object] = {"task_id": task_id, "task_type": "custom", "prompt": "p", "workspace_id": "ws"}
    base.update(kw)
    return TaskRequest.model_validate(base)


def test_fakes_satisfy_protocols() -> None:
    clock = FakeClock()
    assert isinstance(FakeProvider(clock), Provider)
    assert isinstance(FakeProvider(clock), StreamingProvider)
    assert isinstance(FakeContextBuilder(), ContextBuilder)
    assert isinstance(FakeValidator(), Validator)
    assert isinstance(FakeStore(), Store)
    assert isinstance(FakeDelegateService(), DelegateService)

    async def worker(r: TaskRequest, t: CancellationToken) -> TaskResult:
        raise NotImplementedError

    assert isinstance(FakeScheduler(worker, clock), Scheduler)


class TestFakeClock:
    async def test_manual_advance_wakes_sleepers_in_order(self) -> None:
        clock = FakeClock(auto_advance=False)
        woke: list[str] = []

        async def s(name: str, d: float) -> None:
            await clock.sleep(d)
            woke.append(name)

        tasks = [asyncio.create_task(s("b", 2)), asyncio.create_task(s("a", 1))]
        await asyncio.sleep(0)
        clock.advance(1)
        await asyncio.sleep(0)
        assert woke == ["a"]
        clock.advance(1)
        await asyncio.gather(*tasks)
        assert woke == ["a", "b"]


class TestFakeProvider:
    async def test_scripted_replies_then_default(self) -> None:
        p = FakeProvider(FakeClock())
        p.script("fake-small", FakeReply(text="one"))
        assert (await p.generate(inf(), CancellationToken())).text == "one"
        assert "ok" in (await p.generate(inf(), CancellationToken())).text
        assert len(p.calls) == 2

    async def test_typed_errors(self) -> None:
        p = FakeProvider(FakeClock())
        p.script("fake-small", FakeReply(error=DelegateError(ErrorCode.OVERLOADED, "503")))
        with pytest.raises(DelegateError) as ei:
            await p.generate(inf(), CancellationToken())
        assert ei.value.code is ErrorCode.OVERLOADED
        with pytest.raises(DelegateError) as ei:
            await p.generate(inf("missing"), CancellationToken())
        assert ei.value.code is ErrorCode.MODEL_UNAVAILABLE

    async def test_cancellation_during_generation(self) -> None:
        clock = FakeClock(auto_advance=False)
        p = FakeProvider(clock)
        p.script("fake-small", FakeReply(text="slow", delay_s=10))
        tok = CancellationToken()
        task = asyncio.create_task(p.generate(inf(), tok))
        await asyncio.sleep(0)
        assert p.active == 1
        tok.cancel("stop")
        with pytest.raises(DelegateError) as ei:
            await task
        assert ei.value.code is ErrorCode.CANCELLED
        assert p.active == 0

    async def test_null_usage_preserved(self) -> None:
        p = FakeProvider(FakeClock())
        p.script("fake-small", FakeReply(text="x", input_tokens=None, output_tokens=None))
        r = await p.generate(inf(), CancellationToken())
        assert r.usage.input_tokens is None
        assert r.usage.token_count_source.value == "unavailable"

    async def test_stream_chunks(self) -> None:
        p = FakeProvider(FakeClock())
        p.script("fake-small", FakeReply(chunks=("a", "b", "c"), delay_s=0.3))
        assert [c async for c in p.stream(inf(), CancellationToken())] == ["a", "b", "c"]


class TestFakeContextBuilder:
    async def test_evidence_hashes_and_omissions(self) -> None:
        cb = FakeContextBuilder({"ws": {"a.py": "x = 1\ny = 2\n", "b.py": "z" * 3000}})
        bundle = await cb.build(req(relative_paths=["b.py", "a.py", "nope.py"]), budget_tokens=100)
        assert [e.path for e in bundle.evidence] == ["a.py"]
        assert bundle.evidence[0].end_line == 2
        assert {(o.path, o.reason) for o in bundle.omitted_items} == {("b.py", "budget"), ("nope.py", "missing")}
        assert "1: x = 1" in bundle.content

    async def test_denied_and_unknown_workspace(self) -> None:
        cb = FakeContextBuilder({"ws": {"a": "1"}}, denied={".env"})
        with pytest.raises(DelegateError) as ei:
            await cb.build(req(relative_paths=[".env"]), 100)
        assert ei.value.code is ErrorCode.ACCESS_DENIED
        with pytest.raises(DelegateError):
            await cb.build(req(workspace_id="other"), 100)

    async def test_overflow(self) -> None:
        cb = FakeContextBuilder({"ws": {"big": "x" * 10_000}})
        with pytest.raises(DelegateError) as ei:
            await cb.build(req(relative_paths=["big"]), 10)
        assert ei.value.code is ErrorCode.CONTEXT_OVERFLOW


class TestFakeStore:
    async def test_cache_skips_failures_and_metrics_keep_nulls(self) -> None:
        s = FakeStore()
        key = CacheKey(
            provider_id="p",
            model_id="m",
            model_digest="d",
            template_version="1",
            params_hash=H,
            context_hash=H,
            schema_hash=H,
            validation_version="1",
        )
        from multi_agent_delegate.contracts import ErrorInfo

        failed = TaskResult(
            task_id="t",
            status=Status.FAILED,
            timing=Timing(queue_ms=0, total_ms=0),
            error=ErrorInfo(code=ErrorCode.TIMEOUT, retryable=True, safe_message="x"),
        )
        await s.put_cache(key, failed)
        assert await s.get_cache(key) is None
        await s.record_metrics(
            MetricSample(job_id="j", task_type=TaskType.CUSTOM, status=Status.SUCCEEDED, recorded_at=1.0)
        )
        m = await s.query_metrics(MetricsQuery())
        assert m.jobs == 1
        assert m.input_tokens is None
        assert m.p50_total_ms is None


class TestFakeScheduler:
    async def test_dependency_blocking(self) -> None:
        async def worker(r: TaskRequest, t: CancellationToken) -> TaskResult:
            if r.task_id == "b":
                raise DelegateError(ErrorCode.BAD_OUTPUT, "x")
            return TaskResult(
                task_id=r.task_id,
                status=Status.SUCCEEDED,
                output=TextOutput(text=r.task_id),
                timing=Timing(queue_ms=0, total_ms=0),
            )

        s = FakeScheduler(worker, FakeClock())
        ids = await s.submit_batch(
            BatchRequest(batch_id="bb", tasks=(req("a"), req("b"), req("c", dependency_ids=["a", "b"]), req("d")))
        )
        res = {r.task_id: r for r in [await s.wait(i) for i in ids]}
        assert res["a"].status is Status.SUCCEEDED
        assert res["b"].status is Status.FAILED
        assert res["c"].status is Status.BLOCKED
        assert res["c"].error is not None
        assert res["c"].error.code is ErrorCode.DEPENDENCY_FAILED
        assert res["d"].status is Status.SUCCEEDED

    async def test_rejects_bad_graph(self) -> None:
        async def worker(r: TaskRequest, t: CancellationToken) -> TaskResult:
            raise NotImplementedError

        s = FakeScheduler(worker, FakeClock())
        with pytest.raises(DelegateError):
            await s.submit_batch(BatchRequest(batch_id="b", tasks=(req("a", dependency_ids=["zz"]),)))


async def test_fake_service_echo_and_batch_order() -> None:
    svc = FakeDelegateService()
    r = await svc.execute(req("x", task_type="summarize"))
    assert r.status is Status.SUCCEEDED
    b = await svc.execute_batch(BatchRequest(batch_id="b", tasks=(req("1"), req("2"), req("3"))))
    assert [x.task_id for x in b.results] == ["1", "2", "3"]
    assert b.metrics.by_status[Status.SUCCEEDED] == 3
