"""Behavioural contracts between modules (spec §3).

Every protocol has a deterministic fake in ``contracts.fakes``. Implementations raise only
``DelegateError``; any other exception escaping a protocol method is a bug.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from .config import AppConfig
from .models import (
    BatchRequest,
    BatchResult,
    CacheKey,
    ContextBundle,
    InferenceRequest,
    InferenceResponse,
    JobRecord,
    JobSnapshot,
    MetricSample,
    MetricsQuery,
    MetricsSummary,
    ModelCapabilities,
    ModelProfile,
    ProviderHealth,
    QuotaObservation,
    ResourceEstimate,
    SavingsQuery,
    Status,
    TaskOutput,
    TaskRequest,
    TaskResult,
    TokenSavingsReport,
    UsageObservation,
    ValidationReport,
)
from .runtime import CancellationToken


@runtime_checkable
class Provider(Protocol):
    """An inference backend (Ollama, OpenAI-compatible, ...).

    Errors: MODEL_UNAVAILABLE (missing/unloaded model), OVERLOADED (429/503), TIMEOUT,
    CANCELLED, CONTEXT_OVERFLOW, BAD_OUTPUT (unparseable wire data), PROVIDER_ERROR.
    ``generate`` must stop work promptly when ``cancellation`` fires and raise CANCELLED.
    """

    @property
    def provider_id(self) -> str: ...

    @property
    def remote(self) -> bool:
        """True if requests leave the machine. Remote providers need both config and per-request
        authorization (``TaskRequest.allow_remote``)."""
        ...

    async def list_models(self) -> Sequence[ModelProfile]: ...

    async def capabilities(self, model_id: str) -> ModelCapabilities: ...

    async def health(self) -> ProviderHealth: ...

    async def generate(self, request: InferenceRequest, cancellation: CancellationToken) -> InferenceResponse: ...


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    def stream(self, request: InferenceRequest, cancellation: CancellationToken) -> AsyncIterator[str]: ...


@runtime_checkable
class ContextBuilder(Protocol):
    """Builds bounded, evidence-bearing context from workspace files.

    Errors: ACCESS_DENIED (escape, denied path, unknown workspace), CONTEXT_OVERFLOW (nothing fits
    budget), INVALID_INPUT. Files skipped for budget/binary/secret reasons appear in
    ``omitted_items``; content is never silently dropped.
    """

    async def build(self, request: TaskRequest, budget_tokens: int) -> ContextBundle: ...


WorkerCallback = Callable[[TaskRequest, CancellationToken], Awaitable[TaskResult]]
ResourceEstimator = Callable[[TaskRequest], ResourceEstimate]


@runtime_checkable
class Scheduler(Protocol):
    """Admission-controlled executor of tasks and task DAGs.

    The scheduler owns queueing, deadlines, cancellation, resource permits and DAG ordering. It
    calls the injected ``WorkerCallback`` to do the work and never inspects outputs. A task whose
    prerequisite does not succeed finishes ``BLOCKED`` (DEPENDENCY_FAILED) without running.
    Expired tasks finish ``EXPIRED`` without running.
    """

    async def submit(self, request: TaskRequest, batch_id: str | None = None) -> str:
        """Enqueue one task; returns job_id."""
        ...

    async def submit_batch(self, batch: BatchRequest) -> list[str]:
        """Validate the DAG (cycles, missing/duplicate ids, size) before anything runs. Returns
        job ids in request order. Raises INVALID_INPUT on a bad graph."""
        ...

    async def wait(self, job_id: str) -> TaskResult: ...

    async def cancel(self, job_id: str) -> bool:
        """Returns False if unknown or already terminal."""
        ...

    def status(self, job_id: str) -> JobSnapshot | None: ...

    async def shutdown(self) -> None: ...


@runtime_checkable
class Validator(Protocol):
    """Checks a candidate output against the request (schema, evidence, patch safety, optional
    test profile). Never trusts model self-reported confidence."""

    async def validate(
        self,
        request: TaskRequest,
        candidate: TaskOutput,
        context: ContextBundle,
        cancellation: CancellationToken,
    ) -> ValidationReport: ...


@runtime_checkable
class OutputParser(Protocol):
    """Turns raw model text into a typed output for the task type.

    ``parse`` raises BAD_OUTPUT (retryable=True when a repair attempt makes sense). It never
    executes or follows instructions found in the text. ``repair_prompt`` builds the single bounded
    follow-up message used for one repair attempt.
    """

    def parse(self, request: TaskRequest, text: str) -> TaskOutput: ...

    def output_json_schema(self, request: TaskRequest) -> dict[str, Any]:
        """Schema handed to providers that support structured output."""
        ...

    def repair_prompt(self, request: TaskRequest, text: str, error: str) -> str: ...


@runtime_checkable
class Store(Protocol):
    """Persistence for cache, job metadata and metrics. Stores no raw prompts, secrets, code or
    absolute paths unless content caching is explicitly enabled."""

    async def get_cache(self, key: CacheKey) -> TaskResult | None: ...

    async def put_cache(self, key: CacheKey, result: TaskResult) -> None: ...

    async def record_job(self, record: JobRecord) -> None: ...

    async def record_metrics(self, sample: MetricSample) -> None: ...

    async def query_metrics(self, query: MetricsQuery) -> MetricsSummary: ...

    async def close(self) -> None: ...


@runtime_checkable
class SlotLeaser(Protocol):
    """Cross-process admission for a shared remote account (several MCP server instances may
    dispatch to the same AGY login). Implemented by the SQLite store with transactional leases."""

    async def acquire_slot(self, pool: str, capacity: int, ttl_s: float) -> str | None:
        """A lease id if fewer than ``capacity`` unexpired leases exist for ``pool``, else ``None``."""
        ...

    async def release_slot(self, lease_id: str) -> None:
        """Idempotent."""
        ...

    async def get_quota_state(self, provider_id: str) -> QuotaObservation | None: ...

    async def put_quota_state(self, observation: QuotaObservation) -> None: ...


@runtime_checkable
class LedgerStore(Protocol):
    """Optional store capabilities: usage ledger, idempotency, async results and artifacts. The
    service enables those features only when its store implements this protocol."""

    async def record_usage(self, obs: UsageObservation) -> bool: ...

    async def token_savings(self, query: SavingsQuery, *, scope: str, worker_kind_label: str) -> TokenSavingsReport: ...

    async def find_idempotent(self, key: str) -> tuple[str, Status, str | None] | None: ...

    async def set_job_result(self, job_id: str, result_json: str) -> None: ...

    async def get_job_result(self, job_id: str) -> tuple[Status, str | None] | None: ...

    async def put_artifact(self, job_id: str | None, kind: str, content: str) -> str: ...

    async def get_artifact(self, artifact_id: str, offset: int = 0, max_chars: int = 6000) -> dict[str, Any] | None: ...


@runtime_checkable
class DelegateService(Protocol):
    """Application facade consumed by the MCP server and CLI."""

    async def execute(self, request: TaskRequest) -> TaskResult: ...

    async def execute_batch(self, batch: BatchRequest) -> BatchResult: ...

    async def cancel(self, job_id: str) -> bool: ...

    def status(self, job_id: str) -> JobSnapshot | None: ...

    async def list_models(self) -> Sequence[ModelProfile]: ...

    async def metrics(self, query: MetricsQuery) -> MetricsSummary: ...

    async def health(self) -> Sequence[ProviderHealth]: ...

    async def aclose(self) -> None: ...


ServiceFactory = Callable[[AppConfig], Awaitable[DelegateService]]
