"""Deterministic fakes for every protocol. Streams code and test against these, never against a
live GPU. They live in ``contracts`` so every stream shares one copy."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import statistics
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field

from .errors import DelegateError, ErrorCode, ErrorInfo
from .models import (
    EXPECTED_OUTPUT_KIND,
    BatchMetrics,
    BatchRequest,
    BatchResult,
    CacheKey,
    ContextBundle,
    Evidence,
    InferenceRequest,
    InferenceResponse,
    JobRecord,
    JobSnapshot,
    MetricSample,
    MetricsQuery,
    MetricsSummary,
    ModelCapabilities,
    ModelProfile,
    OmittedItem,
    ProviderHealth,
    Status,
    TaskOutput,
    TaskRequest,
    TaskResult,
    TextOutput,
    Timing,
    TokenCountSource,
    Usage,
    ValidationCheck,
    ValidationReport,
)
from .protocols import WorkerCallback
from .runtime import CancellationToken, Clock

# ---------------------------------------------------------------- clock


class FakeClock:
    """Virtual time. ``sleep`` blocks until ``advance`` moves time past the wake-up point, unless
    ``auto_advance`` is set, in which case sleeping jumps time forward immediately (still yielding
    to the loop so ordering stays realistic)."""

    def __init__(self, start: float = 1_000.0, *, auto_advance: bool = True, epoch: float = 1_750_000_000.0):
        self._t = start
        self._epoch_offset = epoch - start
        self.auto_advance = auto_advance
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()

    def monotonic(self) -> float:
        return self._t

    def now(self) -> float:
        return self._t + self._epoch_offset

    async def sleep(self, seconds: float) -> None:
        seconds = max(0.0, seconds)
        if self.auto_advance:
            await asyncio.sleep(0)
            self._t += seconds
            self._wake()
            return
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append((self._t + seconds, next(self._seq), fut))
        self._waiters.sort(key=lambda w: (w[0], w[1]))
        await fut

    def advance(self, seconds: float) -> None:
        self._t += seconds
        self._wake()

    def _wake(self) -> None:
        keep = []
        for at, seq, fut in self._waiters:
            if at <= self._t:
                if not fut.done():
                    fut.set_result(None)
            else:
                keep.append((at, seq, fut))
        self._waiters = keep


async def race_cancel(clock: Clock, seconds: float, token: CancellationToken) -> None:
    """Sleep on ``clock`` but raise CANCELLED as soon as ``token`` fires."""
    sleeper = asyncio.ensure_future(clock.sleep(seconds))
    waiter = asyncio.ensure_future(token.wait())
    try:
        await asyncio.wait({sleeper, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (sleeper, waiter):
            if not t.done():
                t.cancel()
    token.raise_if_cancelled()


# ---------------------------------------------------------------- provider


@dataclass
class FakeReply:
    """One scripted provider reply. ``error`` raises instead of returning. ``chunks`` drives
    ``stream``; if empty, ``text`` is streamed in one piece."""

    text: str = ""
    delay_s: float = 0.0
    error: DelegateError | None = None
    chunks: tuple[str, ...] = ()
    input_tokens: int | None = 10
    output_tokens: int | None = 5
    prefill_ms: float | None = 1.0
    generation_ms: float | None = 2.0


ReplyFn = Callable[[InferenceRequest], FakeReply]


class FakeProvider:
    """Scripted provider. Replies come from a per-model queue, else ``default`` (a reply or a
    function of the request). Records every request it receives in ``calls``."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        provider_id: str = "fake",
        models: Sequence[ModelProfile] | None = None,
        default: FakeReply | ReplyFn | None = None,
        remote: bool = False,
        healthy: bool = True,
    ) -> None:
        self._clock = clock
        self._provider_id = provider_id
        self._remote = remote
        self.healthy = healthy
        self.models: list[ModelProfile] = list(
            models
            or [
                ModelProfile(
                    provider_id=provider_id,
                    model_id="fake-small",
                    digest="sha256:" + "a" * 64,
                    concurrency_cap=2,
                    rank=0,
                    capabilities=ModelCapabilities(structured_output=True, max_context_tokens=8192),
                ),
                ModelProfile(
                    provider_id=provider_id,
                    model_id="fake-large",
                    digest="sha256:" + "b" * 64,
                    concurrency_cap=1,
                    rank=1,
                    capabilities=ModelCapabilities(structured_output=True, max_context_tokens=16384),
                ),
            ]
        )
        self.default: FakeReply | ReplyFn = default or FakeReply(text='{"kind":"text","text":"ok"}')
        self.scripts: dict[str, list[FakeReply]] = {}
        self.calls: list[InferenceRequest] = []
        self.active = 0
        self.max_active = 0

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def remote(self) -> bool:
        return self._remote

    def script(self, model_id: str, *replies: FakeReply) -> None:
        self.scripts.setdefault(model_id, []).extend(replies)

    def _profile(self, model_id: str) -> ModelProfile:
        for m in self.models:
            if m.model_id == model_id:
                return m
        raise DelegateError(ErrorCode.MODEL_UNAVAILABLE, f"model {model_id!r} not available")

    async def list_models(self) -> Sequence[ModelProfile]:
        return list(self.models)

    async def capabilities(self, model_id: str) -> ModelCapabilities:
        return self._profile(model_id).capabilities

    async def health(self) -> ProviderHealth:
        return ProviderHealth(provider_id=self._provider_id, healthy=self.healthy, version="fake-1")

    def _next(self, request: InferenceRequest) -> FakeReply:
        q = self.scripts.get(request.model_id)
        if q:
            return q.pop(0)
        return self.default(request) if callable(self.default) else self.default

    async def generate(self, request: InferenceRequest, cancellation: CancellationToken) -> InferenceResponse:
        cancellation.raise_if_cancelled()
        profile = self._profile(request.model_id)
        self.calls.append(request)
        reply = self._next(request)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if reply.delay_s:
                await race_cancel(self._clock, reply.delay_s, cancellation)
            else:
                await asyncio.sleep(0)
                cancellation.raise_if_cancelled()
            if reply.error is not None:
                raise reply.error
            src = TokenCountSource.PROVIDER if reply.input_tokens is not None else TokenCountSource.UNAVAILABLE
            return InferenceResponse(
                text=reply.text,
                model_id=request.model_id,
                model_digest=profile.digest,
                usage=Usage(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens, token_count_source=src),
                prefill_ms=reply.prefill_ms,
                generation_ms=reply.generation_ms,
            )
        finally:
            self.active -= 1

    async def stream(self, request: InferenceRequest, cancellation: CancellationToken) -> AsyncIterator[str]:
        self._profile(request.model_id)
        self.calls.append(request)
        reply = self._next(request)
        chunks = reply.chunks or (reply.text,)
        per = reply.delay_s / max(1, len(chunks))
        for c in chunks:
            await race_cancel(self._clock, per, cancellation)
            yield c
        if reply.error is not None:
            raise reply.error


# ---------------------------------------------------------------- context


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Conservative fallback estimate (~3 chars/token, rounded up)."""
    return -(-len(text) // 3)


class FakeContextBuilder:
    """In-memory workspace: ``files[workspace_id][relative_path] = text``. Paths not present are
    reported as ``missing``; paths in ``denied`` raise ACCESS_DENIED."""

    def __init__(self, files: dict[str, dict[str, str]] | None = None, denied: set[str] | None = None):
        self.files = files or {}
        self.denied = denied or set()

    async def build(self, request: TaskRequest, budget_tokens: int) -> ContextBundle:
        ws = self.files.get(request.workspace_id)
        if ws is None:
            raise DelegateError(ErrorCode.ACCESS_DENIED, "unknown workspace")
        parts: list[str] = []
        evidence: list[Evidence] = []
        omitted: list[OmittedItem] = []
        hashes: dict[str, str] = {}
        used = 0
        for path in sorted(request.relative_paths):
            if path in self.denied:
                raise DelegateError(ErrorCode.ACCESS_DENIED, "path not permitted")
            text = ws.get(path)
            if text is None:
                omitted.append(OmittedItem(path=path, reason="missing"))
                continue
            numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(text.splitlines()))
            block = f"--- {path}\n{numbered}\n"
            cost = estimate_tokens(block)
            if used + cost > budget_tokens:
                omitted.append(OmittedItem(path=path, reason="budget"))
                continue
            used += cost
            h = sha256_text(text)
            hashes[path] = h
            parts.append(block)
            evidence.append(
                Evidence(path=path, start_line=1, end_line=max(1, len(text.splitlines())), content_sha256=h)
            )
        if request.relative_paths and not parts and omitted and all(o.reason == "budget" for o in omitted):
            raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, "no file fits the context budget")
        return ContextBundle(
            content="".join(parts),
            evidence=tuple(evidence),
            estimated_tokens=used,
            omitted_items=tuple(omitted),
            file_hashes=hashes,
        )


# ---------------------------------------------------------------- validator


class FakeValidator:
    """Passes when the output kind matches the task type, unless a verdict is queued for the task."""

    def __init__(self) -> None:
        self.verdicts: dict[str, list[ValidationReport]] = {}
        self.calls: list[str] = []

    def queue(self, task_id: str, *reports: ValidationReport) -> None:
        self.verdicts.setdefault(task_id, []).extend(reports)

    async def validate(
        self, request: TaskRequest, candidate: TaskOutput, context: ContextBundle, cancellation: CancellationToken
    ) -> ValidationReport:
        cancellation.raise_if_cancelled()
        self.calls.append(request.task_id)
        q = self.verdicts.get(request.task_id)
        if q:
            return q.pop(0)
        ok = candidate.kind == EXPECTED_OUTPUT_KIND[request.task_type]
        return ValidationReport(passed=ok, checks=(ValidationCheck(name="output_kind", passed=ok),), repairable=not ok)


# ---------------------------------------------------------------- store


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


class FakeStore:
    def __init__(self) -> None:
        self.cache: dict[str, TaskResult] = {}
        self.jobs: dict[str, JobRecord] = {}
        self.samples: list[MetricSample] = []
        self.closed = False

    async def get_cache(self, key: CacheKey) -> TaskResult | None:
        return self.cache.get(key.digest())

    async def put_cache(self, key: CacheKey, result: TaskResult) -> None:
        if result.status is not Status.SUCCEEDED:
            return
        self.cache[key.digest()] = result

    async def record_job(self, record: JobRecord) -> None:
        self.jobs[record.job_id] = record

    async def record_metrics(self, sample: MetricSample) -> None:
        self.samples.append(sample)

    async def query_metrics(self, query: MetricsQuery) -> MetricsSummary:
        s = [
            x
            for x in self.samples
            if (query.since is None or x.recorded_at >= query.since)
            and (query.until is None or x.recorded_at <= query.until)
            and (query.task_type is None or x.task_type is query.task_type)
            and (query.model_id is None or x.model_id == query.model_id)
        ][: query.limit]
        totals = sorted(x.total_ms for x in s if x.total_ms is not None)
        tps = [x.tokens_per_s for x in s if x.tokens_per_s is not None]
        ins = [x.input_tokens for x in s if x.input_tokens is not None]
        outs = [x.output_tokens for x in s if x.output_tokens is not None]
        return MetricsSummary(
            jobs=len(s),
            succeeded=sum(x.status is Status.SUCCEEDED for x in s),
            failed=sum(x.status is Status.FAILED for x in s),
            escalated=sum(x.escalated for x in s),
            validation_failures=sum(x.validation_failed for x in s),
            cache_hits=sum(x.cache_hit for x in s),
            retries=sum(x.retries for x in s),
            p50_total_ms=_pct(totals, 50),
            p95_total_ms=_pct(totals, 95),
            mean_tokens_per_s=statistics.fmean(tps) if tps else None,
            input_tokens=sum(ins) if ins else None,
            output_tokens=sum(outs) if outs else None,
        )

    async def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------- scheduler


@dataclass
class _Job:
    job_id: str
    request: TaskRequest
    batch_id: str | None
    snapshot: JobSnapshot
    token: CancellationToken = field(default_factory=CancellationToken)
    done: asyncio.Future[TaskResult] | None = None


def blocked_result(
    request: TaskRequest, status: Status, code: ErrorCode, msg: str, job_id: str | None = None
) -> TaskResult:
    return TaskResult(
        task_id=request.task_id,
        job_id=job_id,
        status=status,
        timing=Timing(queue_ms=0, total_ms=0),
        error=ErrorInfo(code=code, retryable=False, safe_message=msg),
    )


class FakeScheduler:
    """Unbounded, in-order fake. Honours dependency ordering and blocking, and cancellation of
    queued jobs, but has no resource model. Good enough for service and transport tests; the real
    scheduler lives in ``scheduling``."""

    def __init__(self, worker: WorkerCallback, clock: FakeClock) -> None:
        self._worker = worker
        self._clock = clock
        self._jobs: dict[str, _Job] = {}
        self._by_task: dict[tuple[str | None, str], str] = {}
        self._ids = itertools.count(1)

    def _new(self, request: TaskRequest, batch_id: str | None) -> _Job:
        job_id = f"job-{next(self._ids)}"
        snap = JobSnapshot(
            job_id=job_id,
            task_id=request.task_id,
            batch_id=batch_id,
            status=Status.QUEUED,
            priority=request.priority,
            enqueued_at=self._clock.now(),
        )
        job = _Job(job_id, request, batch_id, snap)
        job.done = asyncio.get_running_loop().create_future()
        self._jobs[job_id] = job
        self._by_task[(batch_id, request.task_id)] = job_id
        return job

    async def _run(self, job: _Job) -> None:
        assert job.done is not None
        for dep in job.request.dependency_ids:
            dep_job = self._jobs[self._by_task[(job.batch_id, dep)]]
            assert dep_job.done is not None
            res = await asyncio.shield(dep_job.done)
            if res.status is not Status.SUCCEEDED:
                self._finish(
                    job,
                    blocked_result(
                        job.request,
                        Status.BLOCKED,
                        ErrorCode.DEPENDENCY_FAILED,
                        f"dependency {dep} did not succeed",
                        job.job_id,
                    ),
                )
                return
        if job.token.cancelled:
            self._finish(
                job, blocked_result(job.request, Status.CANCELLED, ErrorCode.CANCELLED, "cancelled", job.job_id)
            )
            return
        job.snapshot = job.snapshot.model_copy(update={"status": Status.RUNNING, "started_at": self._clock.now()})
        try:
            result = await self._worker(job.request, job.token)
        except DelegateError as e:
            status = Status.CANCELLED if e.code is ErrorCode.CANCELLED else Status.FAILED
            result = TaskResult(
                task_id=job.request.task_id, status=status, timing=Timing(queue_ms=0, total_ms=0), error=e.to_info()
            )
        self._finish(job, result.model_copy(update={"job_id": job.job_id}))

    def _finish(self, job: _Job, result: TaskResult) -> None:
        assert job.done is not None
        job.snapshot = job.snapshot.model_copy(
            update={"status": result.status, "finished_at": self._clock.now(), "error": result.error}
        )
        if not job.done.done():
            job.done.set_result(result)

    async def submit(self, request: TaskRequest, batch_id: str | None = None) -> str:
        job = self._new(request, batch_id)
        asyncio.get_running_loop().create_task(self._run(job))
        return job.job_id

    async def submit_batch(self, batch: BatchRequest) -> list[str]:
        ids = [t.task_id for t in batch.tasks]
        if len(set(ids)) != len(ids):
            raise DelegateError(ErrorCode.INVALID_INPUT, "duplicate task ids")
        known = set(ids)
        for t in batch.tasks:
            if any(d not in known for d in t.dependency_ids):
                raise DelegateError(ErrorCode.INVALID_INPUT, "missing dependency id")
        jobs = [self._new(t, batch.batch_id) for t in batch.tasks]
        for j in jobs:
            asyncio.get_running_loop().create_task(self._run(j))
        return [j.job_id for j in jobs]

    async def wait(self, job_id: str) -> TaskResult:
        job = self._jobs.get(job_id)
        if job is None or job.done is None:
            raise DelegateError(ErrorCode.INVALID_INPUT, "unknown job")
        return await asyncio.shield(job.done)

    async def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.snapshot.status.terminal:
            return False
        job.token.cancel("cancelled by caller")
        return True

    def status(self, job_id: str) -> JobSnapshot | None:
        job = self._jobs.get(job_id)
        return job.snapshot if job else None

    async def shutdown(self) -> None:
        for j in self._jobs.values():
            j.token.cancel("shutdown")


# ---------------------------------------------------------------- service


class FakeDelegateService:
    """Canned service for transport/CLI tests. ``responder`` maps a request to a result; the
    default echoes a successful text output. Records every call."""

    def __init__(
        self,
        clock: FakeClock | None = None,
        responder: Callable[[TaskRequest], TaskResult] | None = None,
        models: Sequence[ModelProfile] | None = None,
    ) -> None:
        self._clock = clock or FakeClock()
        self.responder = responder or self._echo
        self.models = list(models or FakeProvider(self._clock).models)
        self.requests: list[TaskRequest] = []
        self.cancelled: list[str] = []
        self.store = FakeStore()
        self.closed = False

    @staticmethod
    def _echo(req: TaskRequest) -> TaskResult:
        return TaskResult(
            task_id=req.task_id,
            job_id=f"job-{req.task_id}",
            status=Status.SUCCEEDED,
            provider_id="fake",
            model_id="fake-small",
            attempts=1,
            output=TextOutput(text=f"echo:{req.task_type.value}"),
            timing=Timing(queue_ms=0, total_ms=1),
        )

    async def execute(self, request: TaskRequest) -> TaskResult:
        self.requests.append(request)
        return self.responder(request)

    async def execute_batch(self, batch: BatchRequest) -> BatchResult:
        results = [await self.execute(t) for t in batch.tasks]
        by: dict[Status, int] = {}
        for r in results:
            by[r.status] = by.get(r.status, 0) + 1
        return BatchResult(
            batch_id=batch.batch_id,
            results=tuple(results),
            metrics=BatchMetrics(
                total=len(results), by_status=by, wall_ms=0, sum_task_ms=sum(r.timing.total_ms for r in results)
            ),
        )

    async def cancel(self, job_id: str) -> bool:
        self.cancelled.append(job_id)
        return False

    def status(self, job_id: str) -> JobSnapshot | None:
        return None

    async def list_models(self) -> Sequence[ModelProfile]:
        return list(self.models)

    async def metrics(self, query: MetricsQuery) -> MetricsSummary:
        return await self.store.query_metrics(query)

    async def health(self) -> Sequence[ProviderHealth]:
        return [ProviderHealth(provider_id="fake", healthy=True, version="fake-1")]

    async def aclose(self) -> None:
        self.closed = True


def output_json(output: TaskOutput) -> str:
    """Serialise an output the way a well-behaved model would reply (for scripting fakes)."""
    return json.dumps(output.model_dump(mode="json"))


# ---------------------------------------------------------------- output parser


class FakeOutputParser:
    """Accepts a JSON object whose ``kind`` matches the task type's expected output. Anything
    else raises BAD_OUTPUT (retryable, so the service may attempt one repair)."""

    def __init__(self) -> None:
        self.repairs: list[str] = []

    def parse(self, request: TaskRequest, text: str) -> TaskOutput:
        from pydantic import TypeAdapter, ValidationError

        try:
            data = json.loads(text)
        except ValueError as e:
            raise DelegateError(ErrorCode.BAD_OUTPUT, "output is not JSON", retryable=True) from e
        if not isinstance(data, dict) or data.get("kind") != EXPECTED_OUTPUT_KIND[request.task_type]:
            raise DelegateError(ErrorCode.BAD_OUTPUT, "unexpected output kind", retryable=True)
        try:
            out: TaskOutput = TypeAdapter(TaskOutput).validate_python(data)
        except ValidationError as e:
            raise DelegateError(ErrorCode.BAD_OUTPUT, "output failed schema", retryable=True) from e
        return out

    def output_json_schema(self, request: TaskRequest) -> dict[str, object]:
        return {"type": "object", "properties": {"kind": {"const": EXPECTED_OUTPUT_KIND[request.task_type]}}}

    def repair_prompt(self, request: TaskRequest, text: str, error: str) -> str:
        self.repairs.append(request.task_id)
        return f"Your previous reply was invalid ({error}). Reply with only the JSON object."
