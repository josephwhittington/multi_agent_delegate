"""``DelegateServiceImpl``: the application service (spec §2, §6 Flow F, §8).

Everything concrete is injected. The service owns the per-task pipeline (the scheduler's worker
callback): authorise -> route -> build context -> cache lookup -> generate -> parse -> validate ->
(retry | repair | promote | escalate) -> result. The scheduler owns queueing, permits, DAG order,
queue expiry and job ids; the service records telemetry around it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, TypeVar

from multi_agent_delegate.contracts import (
    AppConfig,
    CancellationToken,
    Clock,
    ContextBuilder,
    Deadline,
    DelegateError,
    ErrorCode,
    ErrorInfo,
    OutputParser,
    Provider,
    ResourceEstimator,
    Scheduler,
    Store,
    Validator,
    WorkerCallback,
)
from multi_agent_delegate.contracts.models import (
    BatchMetrics,
    BatchRequest,
    BatchResult,
    CacheKey,
    ChatMessage,
    ContextBundle,
    InferenceRequest,
    InferenceResponse,
    JobRecord,
    JobSnapshot,
    MetricSample,
    MetricsQuery,
    MetricsSummary,
    ModelProfile,
    ProviderHealth,
    QuotaObservation,
    ResourceEstimate,
    SavingsQuery,
    Status,
    TaskOutput,
    TaskRequest,
    TaskResult,
    Timing,
    TokenCountSource,
    TokenSavingsReport,
    Usage,
    UsageObservation,
    ValidationReport,
    WorkerKind,
)
from multi_agent_delegate.contracts.protocols import LedgerStore

from . import prompts
from .routing import ModelRegistry, RoutingPolicy, route

logger = logging.getLogger("multi_agent_delegate.service")

T = TypeVar("T")

SchedulerFactory = Callable[[WorkerCallback, ResourceEstimator], Scheduler]
DeadlineTimer = Callable[[float], Awaitable[None]]

#: Base delay for the single transient retry; actual delay is uniform in [base, 2*base).
RETRY_BASE_S = 0.5
#: Errors that may get the single transient retry (when the error instance is retryable).
TRANSIENT_CODES = frozenset(
    {ErrorCode.OVERLOADED, ErrorCode.TIMEOUT, ErrorCode.PROVIDER_ERROR, ErrorCode.RESOURCE_EXHAUSTED}
)
#: Provider errors after which the next-ranked model is tried (counts as a promotion).
PROMOTE_ON_PROVIDER_CODES = frozenset({ErrorCode.MODEL_UNAVAILABLE, ErrorCode.BAD_OUTPUT})
MAX_ESCALATION_REASON = 600
#: Output-token floor: thinking models (qwen3, deepseek-r1) spend output tokens on hidden reasoning,
#: so the generation limit is never set tightly to the expected answer size.
MIN_OUTPUT_TOKENS = 512
UNRESOLVED_DIGEST = "unresolved"


class RandomSource(Protocol):
    def random(self) -> float: ...


def _sha(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _sum_or_none(values: Sequence[int | None]) -> int | None:
    """Total only when every part is known; otherwise unknown (never a fabricated lower bound)."""
    if not values or any(v is None for v in values):
        return None
    return sum(v for v in values if v is not None)


def _fsum_or_none(values: Sequence[float | None]) -> float | None:
    if not values or any(v is None for v in values):
        return None
    return float(sum(v for v in values if v is not None))


@dataclass
class _JobCtx:
    """Per-submission bookkeeping the worker callback cannot get from the scheduler."""

    submitted_at: float
    created_at: float
    batch_id: str | None = None
    job_id: str | None = None
    context_tokens: int | None = None


#: Outputs longer than this many characters are also stored as a retrievable artifact.
ARTIFACT_MIN_CHARS = 3000
#: Fixed per-call Claude-side cost (tool schema, framing) added to the character heuristic.
OVERHEAD_FIXED_TOKENS = 150


@dataclass
class _Run:
    request: TaskRequest
    token: CancellationToken
    ctx: _JobCtx
    deadline: Deadline
    started_at: float
    calls: int = 0
    retries: int = 0
    expired: bool = False
    responses: list[InferenceResponse] = field(default_factory=list)
    validations: list[ValidationReport] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bundles: dict[int, ContextBundle] = field(default_factory=dict)
    last_bundle: ContextBundle | None = None
    provider_id: str | None = None
    model_id: str | None = None


@dataclass(frozen=True)
class _QualityFailure:
    """The model could not produce a valid output: promote, then escalate."""

    profile: ModelProfile
    code: ErrorCode


class DelegateServiceImpl:
    """Implements ``contracts.DelegateService``. See ``docs/service.md`` for the policy details."""

    def __init__(
        self,
        *,
        config: AppConfig,
        providers: Sequence[Provider],
        context: ContextBuilder,
        parser: OutputParser,
        validator: Validator,
        store: Store,
        scheduler_factory: SchedulerFactory,
        clock: Clock,
        rng: RandomSource,
        registry: ModelRegistry,
        validation_version: str = "1",
        deadline_timer: DeadlineTimer | None = None,
    ) -> None:
        ids = [p.provider_id for p in providers]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate provider id")
        self._config = config
        self._providers: dict[str, Provider] = {p.provider_id: p for p in providers}
        self._provider_list = tuple(providers)
        self._context = context
        self._parser = parser
        self._validator = validator
        self._store = store
        self._clock = clock
        self._rng = rng
        self._registry = registry
        self._validation_version = validation_version
        self._deadline_timer: DeadlineTimer = deadline_timer or asyncio.sleep
        self._health: dict[str, bool] = {}
        self._pending: dict[int, _JobCtx] = {}
        self._closed = False
        self._discovered = False
        self._discovery_lock: asyncio.Lock | None = None
        self._scheduler = scheduler_factory(self._work, self._estimate)
        self._ledger: LedgerStore | None = store if isinstance(store, LedgerStore) else None
        self._worker_kinds: dict[str, WorkerKind] = {}
        for spec in config.providers:
            self._worker_kinds[spec.id] = (
                spec.kind if spec.kind in ("agy", "copilot") else ("remote_api" if spec.remote else "local")
            )
        self._background: dict[str, asyncio.Task[TaskResult]] = {}

    # ------------------------------------------------------------ public API

    async def _replay(self, request: TaskRequest) -> TaskResult | str | None:
        """Idempotency: the stored terminal result, the job id of a still-running duplicate, or None."""
        if request.idempotency_key is None or self._ledger is None:
            return None
        found = await self._ledger.find_idempotent(request.idempotency_key)
        if found is None:
            return None
        job_id, status, body = found
        if status.terminal and body:
            try:
                return TaskResult.model_validate_json(body)
            except ValueError:
                return None
        if not status.terminal:
            return job_id
        return None

    async def execute(self, request: TaskRequest) -> TaskResult:
        if request.dependency_ids:
            raise DelegateError(ErrorCode.INVALID_INPUT, "dependency_ids are only valid inside a batch")
        replay = await self._replay(request)
        if isinstance(replay, TaskResult):
            return replay.model_copy(update={"warnings": (*replay.warnings, "idempotent replay of a stored result")})
        if isinstance(replay, str):
            raise DelegateError(
                ErrorCode.WORKSPACE_CONFLICT, f"a job with this idempotency_key is still running: {replay}"
            )
        request, ctx = self._register(request, None)
        try:
            job_id = await self._scheduler.submit(request)
            ctx.job_id = job_id
            await self._record_job(request, ctx, Status.QUEUED)
            result = await self._scheduler.wait(job_id)
        finally:
            self._pending.pop(id(request), None)
        return await self._finalize(request, ctx, result)

    async def execute_batch(self, batch: BatchRequest) -> BatchResult:
        started = self._clock.monotonic()
        ctxs = [self._register(t, batch.batch_id) for t in batch.tasks]
        try:
            # ``batch`` (incl. fail_fast) goes to the scheduler unchanged: it validates the DAG
            # before anything runs and owns dependency blocking.
            job_ids = await self._scheduler.submit_batch(batch)
            for (req, ctx), job_id in zip(ctxs, job_ids, strict=True):
                ctx.job_id = job_id
                await self._record_job(req, ctx, Status.QUEUED)
            raw = await asyncio.gather(*(self._scheduler.wait(j) for j in job_ids))
        finally:
            for req, _ in ctxs:
                self._pending.pop(id(req), None)
        results = [await self._finalize(req, ctx, r) for (req, ctx), r in zip(ctxs, raw, strict=True)]
        wall_ms = (self._clock.monotonic() - started) * 1000.0
        return BatchResult(batch_id=batch.batch_id, results=tuple(results), metrics=_batch_metrics(results, wall_ms))

    async def submit(self, request: TaskRequest) -> tuple[str, TaskResult | None]:
        """Start a task in the background; returns ``(job_id, replayed_result_or_None)``. Poll with
        :meth:`result` / ``status``; cancel with :meth:`cancel`."""
        if request.dependency_ids:
            raise DelegateError(ErrorCode.INVALID_INPUT, "dependency_ids are only valid inside a batch")
        replay = await self._replay(request)
        if isinstance(replay, TaskResult):
            return replay.job_id or "", replay
        if isinstance(replay, str):
            return replay, None
        request, ctx = self._register(request, None)
        try:
            job_id = await self._scheduler.submit(request)
        except BaseException:
            self._pending.pop(id(request), None)
            raise
        ctx.job_id = job_id
        await self._record_job(request, ctx, Status.QUEUED)

        async def finish() -> TaskResult:
            try:
                raw = await self._scheduler.wait(job_id)
            finally:
                self._pending.pop(id(request), None)
            return await self._finalize(request, ctx, raw)

        task = asyncio.create_task(finish())
        self._background[job_id] = task
        task.add_done_callback(lambda _t: self._background.pop(job_id, None))
        return job_id, None

    async def result(self, job_id: str) -> TaskResult | None:
        """Terminal result of a submitted job (from memory or the store), else None."""
        task = self._background.get(job_id)
        if task is not None and task.done() and not task.cancelled():
            return task.result()
        if self._ledger is None:
            return None
        got = await self._ledger.get_job_result(job_id)
        if got is None or got[1] is None:
            return None
        try:
            return TaskResult.model_validate_json(got[1])
        except ValueError:
            return None

    async def get_artifact(self, artifact_id: str, offset: int, max_chars: int) -> dict[str, object] | None:
        if self._ledger is None:
            return None
        return await self._ledger.get_artifact(artifact_id, offset, max_chars)

    async def token_savings(self, query: SavingsQuery, *, scope: str, worker_kind_label: str) -> TokenSavingsReport:
        if self._ledger is None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "usage ledger unavailable with this store")
        return await self._ledger.token_savings(query, scope=scope, worker_kind_label=worker_kind_label)

    def quota_snapshots(self) -> dict[str, QuotaObservation]:
        out: dict[str, QuotaObservation] = {}
        for p in self._provider_list:
            snap = getattr(p, "quota_snapshot", None)
            obs = snap() if callable(snap) else None
            if isinstance(obs, QuotaObservation):
                out[p.provider_id] = obs
        return out

    async def cancel(self, job_id: str) -> bool:
        return await self._scheduler.cancel(job_id)

    def status(self, job_id: str) -> JobSnapshot | None:
        return self._scheduler.status(job_id)

    async def list_models(self) -> Sequence[ModelProfile]:
        await self._ensure_discovered()
        return list(self._registry.profiles())

    async def metrics(self, query: MetricsQuery) -> MetricsSummary:
        return await self._store.query_metrics(query)

    async def health(self) -> Sequence[ProviderHealth]:
        out: list[ProviderHealth] = []
        for p in self._provider_list:
            try:
                h = await p.health()
            except DelegateError as e:
                h = ProviderHealth(provider_id=p.provider_id, healthy=False, detail=e.safe_message[:200])
            self._health[p.provider_id] = h.healthy
            out.append(h)
        return out

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for t in list(self._background.values()):
            t.cancel()
        try:
            await self._scheduler.shutdown()
        finally:
            await self._store.close()

    # ------------------------------------------------------------ submission bookkeeping

    def _register(self, request: TaskRequest, batch_id: str | None) -> tuple[TaskRequest, _JobCtx]:
        # The worker callback receives only the request, so per-job data is keyed by the request
        # object's identity. A request object submitted twice concurrently gets its own copy.
        if id(request) in self._pending:
            request = request.model_copy()
        ctx = _JobCtx(submitted_at=self._clock.monotonic(), created_at=self._clock.now(), batch_id=batch_id)
        self._pending[id(request)] = ctx
        return request, ctx

    async def _finalize(self, request: TaskRequest, ctx: _JobCtx, result: TaskResult) -> TaskResult:
        if ctx.job_id is not None and result.job_id != ctx.job_id:
            result = result.model_copy(update={"job_id": ctx.job_id})
        result = await self._attach_extras(request, ctx, result)
        await self._record_job(request, ctx, result.status, result)
        await self._record_metrics(request, ctx, result)
        await self._record_usage(request, ctx, result)
        if self._ledger is not None and ctx.job_id is not None:
            try:
                await self._ledger.set_job_result(ctx.job_id, result.model_dump_json())
            except DelegateError as e:
                logger.warning("set_job_result failed: %s", e.code)
        return result

    async def _attach_extras(self, request: TaskRequest, ctx: _JobCtx, result: TaskResult) -> TaskResult:
        """Quota snapshot for remote agent workers; full output as an artifact when it is long."""
        update: dict[str, object] = {}
        if result.provider_id is not None:
            obs = self.quota_snapshots().get(result.provider_id)
            if obs is not None:
                update["quota"] = obs
        if result.output is not None and self._ledger is not None:
            body = result.output.model_dump_json()
            if len(body) > ARTIFACT_MIN_CHARS:
                try:
                    aid = await self._ledger.put_artifact(ctx.job_id, result.output.kind, body)
                    update["artifact_refs"] = (*result.artifact_refs, aid)
                except DelegateError as e:
                    logger.warning("put_artifact failed: %s", e.code)
        return result.model_copy(update=update) if update else result

    async def _record_usage(self, request: TaskRequest, ctx: _JobCtx, result: TaskResult) -> None:
        if self._ledger is None or ctx.job_id is None:
            return
        out_json = result.output.model_dump_json() if result.output is not None else ""
        if request.claude_overhead_tokens is not None:
            overhead, source = request.claude_overhead_tokens, "caller"
        else:
            # Partial: only what crosses the MCP boundary (request prompt + returned output).
            overhead = math.ceil((len(request.prompt) + len(out_json)) / 3) + OVERHEAD_FIXED_TOKENS
            source = "estimated"
        u = result.usage
        logical = f"{request.orchestrator_session_id or '-'}/{ctx.batch_id + ':' if ctx.batch_id else ''}"
        logical += request.task_id
        obs = UsageObservation(
            run_id=ctx.job_id,
            session_id=request.orchestrator_session_id,
            logical_task_id=logical[:200],
            parent_id=ctx.batch_id,
            worker_kind=self._worker_kinds.get(result.provider_id or "", "local"),
            provider_id=result.provider_id,
            requested_model=result.model_id,
            task_type=request.task_type,
            status=result.status,
            accepted=result.status is Status.SUCCEEDED,
            validation_passed=all(v.passed for v in result.validation) if result.validation else None,
            attempts=result.attempts,
            cache_hit=result.cache_hit,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cached_tokens=u.cached_tokens,
            thinking_tokens=u.thinking_tokens,
            total_tokens=u.total_tokens,
            usage_source=u.token_count_source,
            ai_credits=u.ai_credits,
            ai_credits_source=u.ai_credits_source if u.ai_credits_source is not None else "none",
            result_bytes=len(out_json.encode()) if out_json else None,
            context_tokens=ctx.context_tokens,
            claude_overhead_tokens=overhead,
            overhead_source=source,
            baseline_task_id=request.baseline_task_id,
            recorded_at=self._clock.now(),
        )
        try:
            await self._ledger.record_usage(obs)
        except DelegateError as e:
            logger.warning("record_usage failed: %s", e.code)

    # ------------------------------------------------------------ telemetry (no prompts/content/paths)

    async def _record_job(
        self,
        request: TaskRequest,
        ctx: _JobCtx,
        status: Status,
        result: TaskResult | None = None,
        run: _Run | None = None,
    ) -> None:
        if ctx.job_id is None:
            return
        provider_id = result.provider_id if result else (run.provider_id if run else None)
        model_id = result.model_id if result else (run.model_id if run else None)
        attempts = result.attempts if result else (run.calls if run else 0)
        record = JobRecord(
            job_id=ctx.job_id,
            task_id=request.task_id,
            batch_id=ctx.batch_id,
            task_type=request.task_type,
            status=status,
            provider_id=provider_id,
            model_id=model_id,
            attempts=attempts,
            error_code=result.error.code.value if result and result.error else None,
            created_at=ctx.created_at,
            updated_at=self._clock.now(),
            idempotency_key=request.idempotency_key,
            session_id=request.orchestrator_session_id,
        )
        try:
            await self._store.record_job(record)
        except DelegateError as e:
            logger.warning("record_job failed: %s", e.code)

    async def _record_metrics(self, request: TaskRequest, ctx: _JobCtx, result: TaskResult) -> None:
        if ctx.job_id is None:
            return
        gen_ms = result.timing.generation_ms
        out_tokens = result.usage.output_tokens
        tps = out_tokens / (gen_ms / 1000.0) if out_tokens is not None and gen_ms else None
        sample = MetricSample(
            job_id=ctx.job_id,
            task_type=request.task_type,
            status=result.status,
            provider_id=result.provider_id,
            model_id=result.model_id,
            queue_ms=result.timing.queue_ms,
            prefill_ms=result.timing.prefill_ms,
            generation_ms=gen_ms,
            total_ms=result.timing.total_ms,
            input_tokens=result.usage.input_tokens,
            output_tokens=out_tokens,
            tokens_per_s=tps,
            retries=max(0, result.attempts - 1),
            escalated=result.status is Status.NEEDS_ESCALATION,
            cache_hit=result.cache_hit,
            validation_failed=any(not v.passed for v in result.validation),
            peak_vram_bytes=result.usage.peak_vram_bytes,
            recorded_at=self._clock.now(),
        )
        try:
            await self._store.record_metrics(sample)
        except DelegateError as e:
            logger.warning("record_metrics failed: %s", e.code)

    # ------------------------------------------------------------ routing and resources

    def _chain(self, request: TaskRequest, run: _Run | None = None) -> tuple[ModelProfile, ...]:
        policy = RoutingPolicy.build(self._config, self._provider_list, self._health)
        decision = route(request, self._registry.profiles(), policy)
        if run is not None:
            run.warnings.extend(decision.warnings)
        return decision.candidates[: 1 + self._config.limits.max_promotions]

    def _estimate(self, request: TaskRequest) -> ResourceEstimate:
        """Pool = primary model; VRAM = the largest KV-cache estimate over the promotion chain
        (``kv_bytes_per_token * effective context``). Weights are a per-pool fixed cost the
        scheduler budget must account for once; unknown estimates count as 0 (slot caps apply)."""
        try:
            chain = self._chain(request)
        except DelegateError:
            return ResourceEstimate(pool="unroutable", slots=1, vram_bytes=0)
        kv = max(
            (p.estimated_kv_bytes_per_token or 0) * min(request.context_tokens, p.capabilities.max_context_tokens)
            for p in chain
        )
        primary = chain[0]
        return ResourceEstimate(pool=f"{primary.provider_id}/{primary.model_id}", slots=1, vram_bytes=kv)

    # ------------------------------------------------------------ worker callback

    async def _work(self, request: TaskRequest, token: CancellationToken) -> TaskResult:
        now = self._clock.monotonic()
        ctx = self._pending.get(id(request)) or _JobCtx(submitted_at=now, created_at=self._clock.now())
        run = _Run(
            request=request,
            token=token,
            ctx=ctx,
            deadline=Deadline(self._clock, ctx.submitted_at + request.timeout_ms / 1000.0),
            started_at=now,
        )
        try:
            return await self._pipeline(run)
        except DelegateError as e:
            return self._error_result(run, e)
        except Exception:
            logger.exception("internal error in service pipeline")
            return self._error_result(run, DelegateError(ErrorCode.PROVIDER_ERROR, "internal error", retryable=False))

    async def _mark(self, run: _Run, status: Status) -> None:
        await self._record_job(run.request, run.ctx, status, run=run)

    def _authorize(self, request: TaskRequest) -> None:
        ws = self._config.workspace(request.workspace_id)
        if ws is None:
            raise DelegateError(ErrorCode.ACCESS_DENIED, "workspace is not configured")
        if request.validation_profile is not None:
            if self._config.profile(request.validation_profile) is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, "unknown validation profile")
            if not ws.trusted:
                raise DelegateError(ErrorCode.ACCESS_DENIED, "validation profiles require a trusted workspace")
        # Proposals (patches/tests) are always allowed; only *applying* them needs
        # allow_patch_apply, and V1 never applies patches.

    def _check_deadline(self, run: _Run) -> None:
        if run.deadline.expired:
            run.expired = True
            raise DelegateError(ErrorCode.TIMEOUT, "deadline exceeded", retryable=False)

    async def _ensure_discovered(self) -> None:
        """Call ``list_models()`` on every provider once, before the first generate: real adapters
        only learn model digests (needed for cache keys) during discovery. Failures are tolerated;
        the provider then reports MODEL_UNAVAILABLE or an unknown digest (no cache)."""
        if self._discovered:
            return
        if self._discovery_lock is None:
            self._discovery_lock = asyncio.Lock()
        async with self._discovery_lock:
            if self._discovered:
                return
            for p in self._provider_list:
                try:
                    await p.list_models()
                except DelegateError as e:
                    logger.warning("model discovery failed for a provider: %s", e.code)
            self._discovered = True

    async def _pipeline(self, run: _Run) -> TaskResult:
        await self._mark(run, Status.PREPARING)
        run.token.raise_if_cancelled()
        self._authorize(run.request)
        self._check_deadline(run)
        await self._ensure_discovered()
        chain = self._chain(run.request, run)
        failure: _QualityFailure | None = None
        for i, profile in enumerate(chain):
            if i > 0:
                run.warnings.append(f"promoted from {chain[i - 1].model_id} to {profile.model_id}")
            outcome = await self._run_model(run, profile)
            if isinstance(outcome, TaskResult):
                return outcome
            failure = outcome
        assert failure is not None
        return self._escalate(run, failure, chain)

    async def _bundle(self, run: _Run, budget: int) -> ContextBundle:
        bundle = run.bundles.get(budget)
        if bundle is None:
            bundle = await self._context.build(run.request, budget)
            run.bundles[budget] = bundle
        run.last_bundle = bundle
        run.ctx.context_tokens = bundle.estimated_tokens
        return bundle

    def _cache_key(
        self,
        request: TaskRequest,
        profile: ModelProfile,
        bundle: ContextBundle,
        schema: dict[str, object],
        inference: InferenceRequest,
    ) -> CacheKey | None:
        digest = profile.digest
        if digest is None:
            if not self._config.storage.allow_unresolved_model_cache:
                return None
            digest = UNRESOLVED_DIGEST
        params = {
            "task_type": request.task_type.value,
            "prompt": hashlib.sha256(request.prompt.encode()).hexdigest(),
            "workspace": request.workspace_id,
            "paths": list(request.relative_paths),
            "output_schema": request.output_schema,
            "context_tokens": inference.context_tokens,
            "max_output_tokens": inference.max_output_tokens,
            "temperature": inference.temperature,
            "seed": inference.seed,
            "structured": inference.json_schema is not None,
        }
        ctx = {
            "files": sorted(bundle.file_hashes.items()),
            "content": hashlib.sha256(bundle.content.encode()).hexdigest(),
            "omitted": [(o.path, o.reason) for o in bundle.omitted_items],
        }
        return CacheKey(
            provider_id=profile.provider_id,
            model_id=profile.model_id,
            model_digest=digest,
            template_version=prompts.TEMPLATE_VERSION,
            params_hash=_sha(params),
            context_hash=_sha(ctx),
            schema_hash=hashlib.sha256(prompts.schema_fingerprint(schema).encode()).hexdigest(),
            validation_version=self._validation_version,
        )

    async def _cache_get(self, run: _Run, key: CacheKey | None) -> TaskResult | None:
        if key is None:
            return None
        try:
            hit = await self._store.get_cache(key)
        except DelegateError as e:
            logger.warning("cache lookup failed: %s", e.code)
            return None
        if hit is None or hit.status is not Status.SUCCEEDED or hit.output is None:
            return None
        return hit.model_copy(
            update={
                "task_id": run.request.task_id,
                "job_id": None,
                "attempts": 0,
                "usage": Usage(),
                "timing": self._timing(run),
                "cache_hit": True,
                "warnings": (*hit.warnings, "served from cache"),
            }
        )

    def _cacheable_key(self, key: CacheKey | None, response: InferenceResponse, run: _Run) -> CacheKey | None:
        """Drop the key when the served model's identity differs from the one we looked up under."""
        if key is None or key.model_digest == UNRESOLVED_DIGEST:
            return key
        if response.model_digest is not None and response.model_digest != key.model_digest:
            run.warnings.append("not cached: model digest changed during the job")
            return None
        return key

    async def _cache_put(self, key: CacheKey | None, result: TaskResult, run: _Run) -> None:
        if key is None or run.token.cancelled or result.status is not Status.SUCCEEDED:
            return
        try:
            await self._store.put_cache(key, result)
        except DelegateError as e:
            logger.warning("cache write failed: %s", e.code)

    async def _guarded(self, run: _Run, fn: Callable[[CancellationToken], Awaitable[T]]) -> T:
        """Run ``fn`` with a child token that fires on caller cancellation or on the deadline."""
        child = CancellationToken(parent=run.token)
        timer = asyncio.ensure_future(self._deadline_timer(run.deadline.remaining_s()))

        def _fire(t: asyncio.Future[None]) -> None:
            if not t.cancelled():
                child.cancel("deadline exceeded")

        timer.add_done_callback(_fire)
        try:
            return await fn(child)
        except DelegateError as e:
            if e.code is ErrorCode.CANCELLED and child.cancelled and not run.token.cancelled:
                run.expired = True
                raise DelegateError(ErrorCode.TIMEOUT, "deadline exceeded", retryable=False) from e
            raise
        finally:
            timer.cancel()

    async def _sleep(self, seconds: float, token: CancellationToken) -> None:
        sleeper = asyncio.ensure_future(self._clock.sleep(seconds))
        waiter = asyncio.ensure_future(token.wait())
        try:
            await asyncio.wait({sleeper, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (sleeper, waiter):
                if not t.done():
                    t.cancel()
        token.raise_if_cancelled()

    async def _backoff(self, run: _Run, error: DelegateError) -> bool:
        """The single jittered retry for a transient error. False when no budget is left or the
        retry would start after the deadline."""
        if run.retries >= self._config.limits.max_retries or not error.retryable:
            return False
        if error.code is ErrorCode.TIMEOUT and run.expired:
            return False
        delay = RETRY_BASE_S * (1.0 + self._rng.random())
        if self._clock.monotonic() + delay >= run.deadline.at:
            run.warnings.append("transient error not retried: retry would start after the deadline")
            return False
        run.retries += 1
        run.warnings.append(f"retried after {error.code.value} with {delay:.2f}s backoff")
        await self._sleep(delay, run.token)
        return True

    async def _run_model(self, run: _Run, profile: ModelProfile) -> TaskResult | _QualityFailure:
        request = run.request
        provider = self._providers[profile.provider_id]
        run.provider_id, run.model_id = profile.provider_id, profile.model_id
        caps = profile.capabilities
        ctx_tokens = min(request.context_tokens, caps.max_context_tokens)
        max_out = min(max(request.max_output_tokens, MIN_OUTPUT_TOKENS), caps.max_output_tokens, ctx_tokens - 1)
        empty = ContextBundle(content="", estimated_tokens=0)
        overhead = prompts.estimate_messages_tokens(prompts.render_messages(request, empty))
        reserve = prompts.REPAIR_RESERVE_TOKENS if self._config.limits.max_repairs else 0
        budget = ctx_tokens - overhead - max_out - reserve
        if budget < 0 or (budget == 0 and request.relative_paths):
            raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, "prompt and output budget exceed the model context")
        bundle = await self._bundle(run, budget)
        run.token.raise_if_cancelled()
        base_messages = prompts.render_messages(request, bundle)
        schema = self._parser.output_json_schema(request)
        messages: tuple[ChatMessage, ...] = base_messages

        def inference(msgs: tuple[ChatMessage, ...]) -> InferenceRequest:
            return InferenceRequest(
                model_id=profile.model_id,
                messages=msgs,
                context_tokens=ctx_tokens,
                max_output_tokens=max_out,
                temperature=0.0,
                seed=0,
                json_schema=schema if caps.structured_output else None,
                correlation_id=f"{request.task_id}:{run.calls + 1}",
            )

        key = self._cache_key(request, profile, bundle, schema, inference(base_messages))
        hit = await self._cache_get(run, key)
        if hit is not None:
            return hit

        repairs = 0
        while True:
            run.token.raise_if_cancelled()
            self._check_deadline(run)
            await self._mark(run, Status.RUNNING)
            inf = inference(messages)
            if not prompts.provider_fits(inf.messages, inf.max_output_tokens, inf.context_tokens):
                raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, "prompt and output budget exceed the model context")
            run.calls += 1
            try:
                response = await self._guarded(run, partial(provider.generate, inf))
            except DelegateError as e:
                if e.code in TRANSIENT_CODES and await self._backoff(run, e):
                    continue
                if e.code in PROMOTE_ON_PROVIDER_CODES:
                    run.failures.append(f"{profile.model_id}: {e.code.value}")
                    return _QualityFailure(profile, e.code)
                raise
            run.responses.append(response)
            self._check_deadline(run)
            truncated = response.finish_reason == "length"
            try:
                if truncated and not response.text.strip():
                    raise DelegateError(ErrorCode.BAD_OUTPUT, "empty output", retryable=True)
                output: TaskOutput = self._parser.parse(request, response.text)
            except DelegateError as e:
                if e.code is not ErrorCode.BAD_OUTPUT:
                    raise
                detail = e.safe_message[:120] + (" (finish_reason=length: output token limit hit)" if truncated else "")
                run.failures.append(f"{profile.model_id}: BAD_OUTPUT ({detail})")
                # A reply cut off at the token limit is always worth one repair attempt.
                if (e.retryable or truncated) and repairs < self._config.limits.max_repairs:
                    repairs += 1
                    prompt = self._parser.repair_prompt(request, response.text, detail)
                    messages = prompts.repair_messages(base_messages, response.text, prompt)
                    continue
                return _QualityFailure(profile, ErrorCode.BAD_OUTPUT)
            await self._mark(run, Status.VALIDATING)
            report = await self._guarded(run, partial(self._validator.validate, request, output, bundle))
            run.validations.append(report)
            if report.passed:
                put_key = self._cacheable_key(key, response, run)
                result = self._success(run, profile, response, output, bundle)
                await self._cache_put(put_key, result, run)
                return result
            failed = [c.name for c in report.checks if not c.passed] or ["unspecified"]
            run.failures.append(f"{profile.model_id}: validation failed [{', '.join(failed)}]")
            if report.repairable and repairs < self._config.limits.max_repairs:
                repairs += 1
                prompt = self._parser.repair_prompt(request, response.text, f"validation failed: {', '.join(failed)}")
                messages = prompts.repair_messages(base_messages, response.text, prompt)
                continue
            return _QualityFailure(profile, ErrorCode.VALIDATION_FAILED)

    # ------------------------------------------------------------ result construction

    def _timing(self, run: _Run) -> Timing:
        now = self._clock.monotonic()
        return Timing(
            queue_ms=max(0.0, (run.started_at - run.ctx.submitted_at) * 1000.0),
            prefill_ms=_fsum_or_none([r.prefill_ms for r in run.responses]),
            generation_ms=_fsum_or_none([r.generation_ms for r in run.responses]),
            total_ms=max(0.0, (now - run.ctx.submitted_at) * 1000.0),
        )

    def _usage(self, run: _Run) -> Usage:
        usages = [r.usage for r in run.responses]
        if not usages:
            return Usage()
        sources = {u.token_count_source for u in usages}
        if sources == {TokenCountSource.PROVIDER}:
            source = TokenCountSource.PROVIDER
        elif TokenCountSource.UNAVAILABLE in sources:
            source = TokenCountSource.UNAVAILABLE
        else:
            source = TokenCountSource.ESTIMATED
        vram = [u.peak_vram_bytes for u in usages if u.peak_vram_bytes is not None]
        # Native AI credits (Copilot): summed over attempts that report them; "estimated" if any
        # contributing attempt was an estimate. Null when no attempt reported credits.
        credit_usages = [u for u in usages if u.ai_credits is not None]
        credits = math.fsum(u.ai_credits for u in credit_usages if u.ai_credits is not None) if credit_usages else None
        credit_source = (
            None
            if not credit_usages
            else ("provider" if all(u.ai_credits_source == "provider" for u in credit_usages) else "estimated")
        )
        return Usage(
            input_tokens=_sum_or_none([u.input_tokens for u in usages]),
            output_tokens=_sum_or_none([u.output_tokens for u in usages]),
            cached_tokens=_sum_or_none([u.cached_tokens for u in usages]),
            thinking_tokens=_sum_or_none([u.thinking_tokens for u in usages]),
            total_tokens=_sum_or_none([u.total_tokens for u in usages]),
            peak_vram_bytes=max(vram) if vram else None,
            token_count_source=source,
            ai_credits=credits,
            ai_credits_source=credit_source,
        )

    def _omission_warnings(self, run: _Run) -> list[str]:
        bundle = run.last_bundle
        if bundle is None or not bundle.omitted_items:
            return []
        listed = ", ".join(f"{o.path} ({o.reason})" for o in bundle.omitted_items[:10])
        more = len(bundle.omitted_items) - 10
        return [f"files not examined: {listed}" + (f" and {more} more" if more > 0 else "")]

    def _warnings(self, run: _Run) -> tuple[str, ...]:
        return tuple(dict.fromkeys([*run.warnings, *self._omission_warnings(run)]))

    def _success(
        self,
        run: _Run,
        profile: ModelProfile,
        response: InferenceResponse,
        output: TaskOutput,
        bundle: ContextBundle,
    ) -> TaskResult:
        warnings = list(self._warnings(run))
        returned = prompts.estimate_tokens(json.dumps(output.model_dump(mode="json")))
        if returned > self._config.limits.max_return_tokens:
            warnings.append(
                f"output is ~{returned} tokens, above max_return_tokens={self._config.limits.max_return_tokens}"
            )
        return TaskResult(
            task_id=run.request.task_id,
            status=Status.SUCCEEDED,
            provider_id=profile.provider_id,
            model_id=profile.model_id,
            model_digest=response.model_digest or profile.digest,
            attempts=run.calls,
            output=output,
            evidence=bundle.evidence,
            validation=tuple(run.validations),
            usage=self._usage(run),
            timing=self._timing(run),
            warnings=tuple(warnings),
        )

    def _escalate(self, run: _Run, failure: _QualityFailure, chain: tuple[ModelProfile, ...]) -> TaskResult:
        if failure.code is ErrorCode.MODEL_UNAVAILABLE:
            return self._error_result(
                run, DelegateError(ErrorCode.MODEL_UNAVAILABLE, "no candidate model was available", retryable=False)
            )
        models = ", ".join(p.model_id for p in chain)
        reason = (f"no validated output after {run.calls} attempt(s) on {models}: " + "; ".join(run.failures[-4:]))[
            :MAX_ESCALATION_REASON
        ]
        bundle = run.last_bundle
        return TaskResult(
            task_id=run.request.task_id,
            status=Status.NEEDS_ESCALATION,
            provider_id=failure.profile.provider_id,
            model_id=failure.profile.model_id,
            model_digest=failure.profile.digest,
            attempts=run.calls,
            evidence=bundle.evidence if bundle else (),
            validation=tuple(run.validations),
            usage=self._usage(run),
            timing=self._timing(run),
            warnings=(*self._warnings(run), "candidate output withheld: it did not pass validation"),
            escalation_reason=reason,
            error=ErrorInfo(code=failure.code, retryable=False, safe_message=reason),
        )

    def _error_result(self, run: _Run, error: DelegateError) -> TaskResult:
        if error.code is ErrorCode.CANCELLED or run.token.cancelled:
            status = Status.CANCELLED
            if error.code is not ErrorCode.CANCELLED:
                error = DelegateError(ErrorCode.CANCELLED, run.token.reason or "cancelled")
        elif run.expired and error.code is ErrorCode.TIMEOUT:
            status = Status.EXPIRED
        else:
            status = Status.FAILED
        bundle = run.last_bundle
        return TaskResult(
            task_id=run.request.task_id,
            status=status,
            provider_id=run.provider_id,
            model_id=run.model_id,
            attempts=run.calls,
            evidence=bundle.evidence if bundle else (),
            validation=tuple(run.validations),
            usage=self._usage(run),
            timing=self._timing(run),
            warnings=self._warnings(run),
            error=error.to_info(),
        )


def _batch_metrics(results: Sequence[TaskResult], wall_ms: float) -> BatchMetrics:
    by_status: dict[Status, int] = {}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    ins = [r.usage.input_tokens for r in results if r.usage.input_tokens is not None]
    outs = [r.usage.output_tokens for r in results if r.usage.output_tokens is not None]
    return BatchMetrics(
        total=len(results),
        by_status=by_status,
        wall_ms=max(0.0, wall_ms),
        sum_task_ms=sum(r.timing.total_ms for r in results),
        input_tokens=sum(ins) if ins else None,
        output_tokens=sum(outs) if outs else None,
        cache_hits=sum(r.cache_hit for r in results),
    )


__all__ = ["RETRY_BASE_S", "DeadlineTimer", "DelegateServiceImpl", "RandomSource", "SchedulerFactory"]
