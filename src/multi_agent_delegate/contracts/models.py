"""Wire and internal data contracts (spec §3).

Rules:
- Additive, optional fields are compatible changes (review required).
- Removing/renaming a field, narrowing a type or changing semantics bumps ``SCHEMA_VERSION``.
- Every model forbids unknown fields so drift is caught at the boundary.
- Metrics that are unknown stay ``None``; never fabricate zeros.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import ErrorInfo

SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})

MAX_BATCH_NODES = 64
MAX_PATHS_PER_TASK = 64
MAX_PROMPT_CHARS = 32_000

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _check_id(v: str) -> str:
    if not _ID_RE.match(v):
        raise ValueError("ids must match [A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
    return v


def _check_relative_path(v: str) -> str:
    """Syntactic check only. Authorization (canonicalisation, symlinks, junctions, roots) is the
    context layer's job; this just rejects obviously non-relative input early."""
    if not v or len(v) > 1024:
        raise ValueError("path must be 1..1024 chars")
    if "\x00" in v:
        raise ValueError("path contains NUL")
    norm = v.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("//") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError("path must be workspace-relative")
    if any(part == ".." for part in norm.split("/")):
        raise ValueError("path must not contain '..'")
    return v


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=False)


# ---------------------------------------------------------------- enums


class TaskType(StrEnum):
    SUMMARIZE = "summarize"
    EXTRACT = "extract"
    CLASSIFY = "classify"
    EXPLAIN_CODE = "explain_code"
    REVIEW_CODE = "review_code"
    GENERATE_TESTS = "generate_tests"
    GENERATE_CODE = "generate_code"
    PROPOSE_PATCH = "propose_patch"
    ANALYZE_LOGS = "analyze_logs"
    CUSTOM = "custom"


class Status(StrEnum):
    QUEUED = "queued"
    PREPARING = "preparing"
    RUNNING = "running"
    VALIDATING = "validating"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    NEEDS_ESCALATION = "needs_escalation"
    BLOCKED = "blocked"

    @property
    def terminal(self) -> bool:
        return self in TERMINAL_STATUSES


TERMINAL_STATUSES: frozenset[Status] = frozenset(
    {
        Status.SUCCEEDED,
        Status.FAILED,
        Status.CANCELLED,
        Status.EXPIRED,
        Status.NEEDS_ESCALATION,
        Status.BLOCKED,
    }
)

#: Legal state transitions. Scheduler and service must only move along these edges.
STATUS_TRANSITIONS: dict[Status, frozenset[Status]] = {
    Status.QUEUED: frozenset({Status.PREPARING, Status.CANCELLED, Status.EXPIRED, Status.BLOCKED}),
    Status.PREPARING: frozenset({Status.RUNNING, Status.FAILED, Status.CANCELLED, Status.EXPIRED}),
    Status.RUNNING: frozenset(
        {Status.VALIDATING, Status.SUCCEEDED, Status.FAILED, Status.CANCELLED, Status.EXPIRED, Status.NEEDS_ESCALATION}
    ),
    Status.VALIDATING: frozenset(
        {Status.RUNNING, Status.SUCCEEDED, Status.FAILED, Status.CANCELLED, Status.EXPIRED, Status.NEEDS_ESCALATION}
    ),
    **{s: frozenset() for s in TERMINAL_STATUSES},
}


class Priority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"

    @property
    def rank(self) -> int:
        return {"low": 0, "normal": 1, "high": 2}[self.value]


class TokenCountSource(StrEnum):
    PROVIDER = "provider"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class ArtifactKind(StrEnum):
    PATCH = "patch"
    REPORT = "report"
    DATA = "data"
    LOG = "log"
    TEST_OUTPUT = "test_output"


class Severity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------- small value objects


class Evidence(_Model):
    """A grounded citation: workspace-relative path, 1-based inclusive line range and the SHA-256
    of the file content that was read."""

    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content_sha256: Sha256

    @field_validator("path")
    @classmethod
    def _path(cls, v: str) -> str:
        return _check_relative_path(v)

    @model_validator(mode="after")
    def _order(self) -> Evidence:
        if self.end_line < self.start_line:
            raise ValueError("end_line < start_line")
        return self


class Usage(_Model):
    """Provider-reported token counts. ``cached_tokens`` is a subset of ``input_tokens`` and
    ``thinking_tokens`` a subset of ``output_tokens``; ``total_tokens`` is the provider's own
    total when it reports one. Never add subsets to their parents again."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    peak_vram_bytes: int | None = Field(default=None, ge=0)
    token_count_source: TokenCountSource = TokenCountSource.UNAVAILABLE
    thinking_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    #: Native Copilot AI credits for the run (``totalNanoAiu`` / 1e9); never derived from tokens.
    ai_credits: float | None = Field(default=None, ge=0)
    #: None when no credit figure exists (kept null so compact MCP results stay unchanged).
    ai_credits_source: Literal["provider", "estimated"] | None = None


class Timing(_Model):
    queue_ms: float = Field(ge=0)
    prefill_ms: float | None = Field(default=None, ge=0)
    generation_ms: float | None = Field(default=None, ge=0)
    total_ms: float = Field(ge=0)


class Artifact(_Model):
    path: str
    sha256: Sha256
    content_type: str
    byte_count: int = Field(ge=0)
    kind: ArtifactKind
    base_revision: str | None = None
    expected_hashes: dict[str, Sha256] | None = None

    @field_validator("path")
    @classmethod
    def _path(cls, v: str) -> str:
        return _check_relative_path(v)


class ValidationCheck(_Model):
    name: str
    passed: bool
    detail: str = Field(default="", max_length=4000)
    exit_code: int | None = None
    duration_ms: float | None = Field(default=None, ge=0)


class ValidationReport(_Model):
    passed: bool
    checks: tuple[ValidationCheck, ...] = ()
    repairable: bool = False
    validator_version: str = "1"

    @model_validator(mode="after")
    def _consistent(self) -> ValidationReport:
        if self.passed and any(not c.passed for c in self.checks):
            raise ValueError("report cannot pass with failing checks")
        return self


# ---------------------------------------------------------------- typed outputs (discriminated on "kind")


class SummaryOutput(_Model):
    kind: Literal["summary"] = "summary"
    summary: str
    key_points: tuple[str, ...] = ()


class ExtractOutput(_Model):
    kind: Literal["extract"] = "extract"
    data: dict[str, Any]


class ClassifyOutput(_Model):
    kind: Literal["classify"] = "classify"
    label: str
    labels: tuple[str, ...] = ()
    rationale: str | None = None


class ExplanationOutput(_Model):
    kind: Literal["explanation"] = "explanation"
    explanation: str


class Finding(_Model):
    severity: Severity
    title: str
    detail: str
    evidence: tuple[Evidence, ...] = ()
    uncertainty: Literal["low", "medium", "high"] = "medium"


class ReviewOutput(_Model):
    kind: Literal["review"] = "review"
    findings: tuple[Finding, ...] = ()
    summary: str = ""


class PatchOutput(_Model):
    """Unified diff proposal. Never applied implicitly. ``expected_hashes`` maps each touched
    workspace-relative path to the SHA-256 of the base it was written against."""

    kind: Literal["patch"] = "patch"
    diff: str
    base_revision: str | None = None
    expected_hashes: dict[str, Sha256] = Field(default_factory=dict)
    description: str = ""


class CodeOutput(_Model):
    kind: Literal["code"] = "code"
    language: str | None = None
    code: str
    path_hint: str | None = None


class LogCluster(_Model):
    signature: str
    count: int = Field(ge=1)
    explanation: str
    evidence: tuple[Evidence, ...] = ()


class LogAnalysisOutput(_Model):
    kind: Literal["log_analysis"] = "log_analysis"
    clusters: tuple[LogCluster, ...] = ()
    summary: str = ""


class TextOutput(_Model):
    kind: Literal["text"] = "text"
    text: str


TaskOutput = Annotated[
    SummaryOutput
    | ExtractOutput
    | ClassifyOutput
    | ExplanationOutput
    | ReviewOutput
    | PatchOutput
    | CodeOutput
    | LogAnalysisOutput
    | TextOutput,
    Field(discriminator="kind"),
]

#: The output kind each task type is expected to produce (service + validator use this).
EXPECTED_OUTPUT_KIND: dict[TaskType, str] = {
    TaskType.SUMMARIZE: "summary",
    TaskType.EXTRACT: "extract",
    TaskType.CLASSIFY: "classify",
    TaskType.EXPLAIN_CODE: "explanation",
    TaskType.REVIEW_CODE: "review",
    TaskType.GENERATE_TESTS: "patch",
    TaskType.GENERATE_CODE: "code",
    TaskType.PROPOSE_PATCH: "patch",
    TaskType.ANALYZE_LOGS: "log_analysis",
    TaskType.CUSTOM: "text",
}


# ---------------------------------------------------------------- requests / results


class TaskRequest(_Model):
    schema_version: str = SCHEMA_VERSION
    task_id: str
    task_type: TaskType
    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    workspace_id: str
    relative_paths: tuple[str, ...] = Field(default=(), max_length=MAX_PATHS_PER_TASK)
    dependency_ids: tuple[str, ...] = ()
    model_hint: str | None = None
    context_tokens: int = Field(default=4096, ge=256, le=262_144)
    max_output_tokens: int = Field(default=1024, ge=16, le=32_768)
    timeout_ms: int = Field(default=120_000, ge=100, le=3_600_000)
    priority: Priority = Priority.NORMAL
    allow_remote: bool = False
    allow_patch: bool = False
    validation_profile: str | None = None
    #: For extract tasks: the JSON schema the output ``data`` must satisfy.
    output_schema: dict[str, Any] | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    #: Opaque id of the orchestrating (Claude) session; groups usage for get_token_savings.
    orchestrator_session_id: str | None = None
    #: Reference to an approved direct-Claude calibration case (token-savings baseline).
    baseline_task_id: str | None = None
    #: Same key + terminal result = the stored result is returned instead of re-running.
    idempotency_key: str | None = None
    #: Route to this provider first; with ``allowed_providers`` it is the only candidate set.
    preferred_provider: str | None = None
    #: When set, routing never leaves these providers (no silent local/cloud fallback).
    allowed_providers: tuple[str, ...] | None = None
    #: Caller-supplied Claude-side tokens spent on this task (planning, review). Optional.
    claude_overhead_tokens: int | None = Field(default=None, ge=0)

    @field_validator("orchestrator_session_id", "baseline_task_id", "idempotency_key")
    @classmethod
    def _opt_ids(cls, v: str | None) -> str | None:
        return None if v is None else _check_id(v)

    @field_validator("schema_version")
    @classmethod
    def _ver(cls, v: str) -> str:
        if v not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported schema_version {v!r}")
        return v

    @field_validator("task_id", "workspace_id")
    @classmethod
    def _ids(cls, v: str) -> str:
        return _check_id(v)

    @field_validator("dependency_ids")
    @classmethod
    def _deps(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for d in v:
            _check_id(d)
        if len(set(v)) != len(v):
            raise ValueError("duplicate dependency id")
        return v

    @field_validator("relative_paths")
    @classmethod
    def _paths(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for p in v:
            _check_relative_path(p)
        return v

    @model_validator(mode="after")
    def _self_dep(self) -> TaskRequest:
        if self.task_id in self.dependency_ids:
            raise ValueError("task cannot depend on itself")
        return self


class QuotaBucket(_Model):
    """One provider-reported quota window (e.g. AGY ``gemini-5h``). Native units only."""

    id: str
    window: str
    remaining_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    reset_at: float | None = None


class QuotaObservation(_Model):
    provider_id: str
    state: Literal["available", "unknown", "cooldown", "exhausted", "auth_required", "disabled"]
    observed_at: float
    source: Literal["provider", "application"]
    buckets: tuple[QuotaBucket, ...] = ()
    cooldown_until: float | None = None
    detail: str = Field(default="", max_length=500)


class TaskResult(_Model):
    schema_version: str = SCHEMA_VERSION
    task_id: str
    job_id: str | None = None
    status: Status
    provider_id: str | None = None
    model_id: str | None = None
    model_digest: str | None = None
    attempts: int = Field(default=0, ge=0)
    output: TaskOutput | None = None
    evidence: tuple[Evidence, ...] = ()
    validation: tuple[ValidationReport, ...] = ()
    artifacts: tuple[Artifact, ...] = ()
    usage: Usage = Field(default_factory=Usage)
    timing: Timing
    warnings: tuple[str, ...] = ()
    escalation_reason: str | None = None
    error: ErrorInfo | None = None
    cache_hit: bool = False
    #: Ids of stored artifacts holding output too large for the response (see get_artifact).
    artifact_refs: tuple[str, ...] = ()
    #: Quota state observed around a remote-worker run (AGY).
    quota: QuotaObservation | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TaskResult:
        if self.status is Status.SUCCEEDED:
            if self.error is not None:
                raise ValueError("succeeded result cannot carry an error")
            if self.output is None:
                raise ValueError("succeeded result must carry output")
        if self.status is Status.NEEDS_ESCALATION and not self.escalation_reason:
            raise ValueError("needs_escalation requires escalation_reason")
        if self.status in (Status.FAILED, Status.EXPIRED, Status.CANCELLED, Status.BLOCKED) and self.error is None:
            raise ValueError(f"{self.status} result must carry an error")
        return self


class BatchRequest(_Model):
    schema_version: str = SCHEMA_VERSION
    batch_id: str
    tasks: tuple[TaskRequest, ...] = Field(min_length=1, max_length=MAX_BATCH_NODES)
    fail_fast: bool = False

    @field_validator("batch_id")
    @classmethod
    def _bid(cls, v: str) -> str:
        return _check_id(v)


class BatchMetrics(_Model):
    total: int
    by_status: dict[Status, int]
    wall_ms: float = Field(ge=0)
    sum_task_ms: float = Field(ge=0)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_hits: int = 0


class BatchResult(_Model):
    schema_version: str = SCHEMA_VERSION
    batch_id: str
    #: In the same order as ``BatchRequest.tasks``.
    results: tuple[TaskResult, ...]
    metrics: BatchMetrics


# ---------------------------------------------------------------- provider side


class ChatMessage(_Model):
    role: Literal["system", "user", "assistant"]
    content: str


class InferenceRequest(_Model):
    model_id: str
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    context_tokens: int = Field(ge=256)
    max_output_tokens: int = Field(ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int | None = 0
    #: JSON schema for structured output when the provider supports it; else ``None``.
    json_schema: dict[str, Any] | None = None
    stop: tuple[str, ...] = ()
    correlation_id: str


class InferenceResponse(_Model):
    text: str
    model_id: str
    model_digest: str | None = None
    usage: Usage = Field(default_factory=Usage)
    prefill_ms: float | None = None
    generation_ms: float | None = None
    finish_reason: Literal["stop", "length", "error", "cancelled"] = "stop"


class ModelCapabilities(_Model):
    structured_output: bool = False
    tools: bool = False
    max_context_tokens: int = 4096
    max_output_tokens: int = 2048
    vision: bool = False


class ModelProfile(_Model):
    """Data-driven registry entry (spec §5). Unknown models get conservative defaults."""

    provider_id: str
    model_id: str
    digest: str | None = None
    quantization: str | None = None
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    estimated_weights_bytes: int | None = None
    estimated_kv_bytes_per_token: int | None = None
    concurrency_cap: int = Field(default=1, ge=1)
    allowed_tasks: frozenset[TaskType] = frozenset(TaskType)
    remote: bool = False
    rank: int = 0
    """Routing order within a task type: lower = smaller/cheaper, tried first."""


class ProviderHealth(_Model):
    provider_id: str
    healthy: bool
    detail: str = ""
    version: str | None = None
    loaded_models: tuple[str, ...] = ()


# ---------------------------------------------------------------- context


class OmittedItem(_Model):
    path: str
    reason: Literal["budget", "binary", "oversize", "secret", "denied", "ignored", "missing", "truncated", "duplicate"]
    detail: str = ""


class ContextBundle(_Model):
    content: str
    evidence: tuple[Evidence, ...] = ()
    estimated_tokens: int = Field(ge=0)
    omitted_items: tuple[OmittedItem, ...] = ()
    file_hashes: dict[str, Sha256] = Field(default_factory=dict)
    token_count_source: TokenCountSource = TokenCountSource.ESTIMATED


# ---------------------------------------------------------------- scheduler


class ResourceEstimate(_Model):
    """What admitting a job reserves from the shared GPU budget and slot pools."""

    pool: str
    """Concurrency pool key, normally ``provider_id/model_id``."""
    slots: int = Field(default=1, ge=1)
    vram_bytes: int = Field(default=0, ge=0)


class JobSnapshot(_Model):
    job_id: str
    task_id: str
    batch_id: str | None = None
    status: Status
    priority: Priority
    enqueued_at: float
    started_at: float | None = None
    finished_at: float | None = None
    error: ErrorInfo | None = None


# ---------------------------------------------------------------- storage / telemetry


class CacheKey(_Model):
    provider_id: str
    model_id: str
    model_digest: str
    template_version: str
    params_hash: Sha256
    context_hash: Sha256
    schema_hash: Sha256
    validation_version: str

    def digest(self) -> str:
        import hashlib

        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class JobRecord(_Model):
    """Persisted job metadata. No prompts, file content or absolute paths (spec §7/§8)."""

    job_id: str
    task_id: str
    batch_id: str | None = None
    task_type: TaskType
    status: Status
    provider_id: str | None = None
    model_id: str | None = None
    attempts: int = 0
    error_code: str | None = None
    created_at: float
    updated_at: float
    idempotency_key: str | None = None
    session_id: str | None = None


class MetricSample(_Model):
    job_id: str
    task_type: TaskType
    status: Status
    provider_id: str | None = None
    model_id: str | None = None
    queue_ms: float | None = None
    prefill_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_per_s: float | None = None
    retries: int = 0
    escalated: bool = False
    cache_hit: bool = False
    validation_failed: bool = False
    peak_vram_bytes: int | None = None
    recorded_at: float


class MetricsQuery(_Model):
    since: float | None = None
    until: float | None = None
    task_type: TaskType | None = None
    model_id: str | None = None
    limit: int = Field(default=10_000, ge=1, le=1_000_000)


class MetricsSummary(_Model):
    jobs: int
    succeeded: int
    failed: int
    escalated: int
    validation_failures: int
    cache_hits: int
    retries: int
    p50_total_ms: float | None = None
    p95_total_ms: float | None = None
    mean_tokens_per_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    #: Explicitly labelled; never presented as billing data.
    estimated_claude_tokens_avoided: int | None = None
    note: str = "token savings are estimates, not billing data"


# ---------------------------------------------------------------- token-savings ledger

WorkerKind = Literal["local", "agy", "copilot", "gemini_cli", "remote_api"]


class UsageObservation(_Model):
    """One worker run (all its internal attempts) in the savings ledger. Numbers and ids only.

    Idempotent on ``(run_id, attempt_id, source_event)``. ``logical_task_id`` groups repeated runs
    of the same piece of work (caller retries) so accepted work is counted once."""

    run_id: str
    attempt_id: str = "final"
    source_event: str = "service"
    session_id: str | None = None
    logical_task_id: str
    parent_id: str | None = None
    worker_kind: WorkerKind
    provider_id: str | None = None
    requested_model: str | None = None
    actual_model: str | None = None
    task_type: TaskType
    status: Status
    accepted: bool
    validation_passed: bool | None = None
    attempts: int = Field(default=1, ge=0)
    cache_hit: bool = False
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    thinking_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    usage_source: TokenCountSource = TokenCountSource.UNAVAILABLE
    #: Native AI credits (Copilot); null when the worker does not report them.
    ai_credits: float | None = Field(default=None, ge=0)
    ai_credits_source: Literal["provider", "estimated", "none"] = "none"
    result_bytes: int | None = Field(default=None, ge=0)
    #: Estimated size of the staged context (drives the baseline size bucket).
    context_tokens: int | None = Field(default=None, ge=0)
    claude_overhead_tokens: int | None = Field(default=None, ge=0)
    overhead_source: Literal["caller", "estimated", "none"] = "none"
    baseline_task_id: str | None = None
    recorded_at: float


class SavingsBaseline(_Model):
    """Aggregate direct-Claude cost for one task class and size bucket, from opt-in paired runs."""

    version: str = Field(min_length=1, max_length=64)
    task_type: TaskType
    size_bucket: Literal["s", "m", "l"]
    direct_claude_tokens: float = Field(ge=0)
    sample_count: int = Field(ge=1)
    stdev_tokens: float | None = Field(default=None, ge=0)
    method: str = Field(min_length=1, max_length=500)
    created_at: float


class SavingsQuery(_Model):
    """Resolved (absolute, half-open) filter for a savings report."""

    start_at: float | None = None
    end_at: float | None = None
    session_id: str | None = None
    worker_kinds: tuple[WorkerKind, ...] | None = None
    model: str | None = None
    breakdown_by: Literal["provider", "model", "task_type", "day"] = "model"
    timezone: str = "UTC"
    page_size: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class WorkerTotals(_Model):
    """Measured worker usage plus the (estimated) Claude-side comparison for one slice of data."""

    key: str
    attempted_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    retry_count: int = 0
    cache_hits: int = 0
    runs: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    runs_with_known_tokens: int = 0
    runs_with_estimated_tokens: int = 0
    runs_with_missing_tokens: int = 0
    ai_credits: float | None = None
    ai_credits_known_rows: int = 0
    wasted_runs: int = 0
    wasted_total_tokens: int | None = None
    observed_claude_overhead_tokens: int | None = None
    estimated_claude_overhead_tokens: int | None = None
    overhead_is_partial: bool = True
    comparable_tasks: int = 0
    estimated_direct_claude_tokens: int | None = None
    estimated_net_claude_tokens_saved: int | None = None
    estimated_savings_percent: float | None = None
    estimate_coverage: float | None = None


class TokenSavingsReport(_Model):
    scope: str
    start_at: float | None = None
    end_at: float | None = None
    timezone: str
    session_id: str | None = None
    worker_kind: str
    totals: WorkerTotals
    #: Separate rows per worker kind (local vs AGY are never mixed into one estimate).
    by_worker: tuple[WorkerTotals, ...] = ()
    breakdown_by: str
    breakdown: tuple[WorkerTotals, ...] = ()
    next_cursor: str | None = None
    baseline_version: str | None = None
    baseline_sample_count: int | None = None
    unknown_token_task_count: int = 0
    warnings: tuple[str, ...] = ()
    note: str = (
        "Savings are estimates against an opt-in direct-Claude baseline; worker tokens are not Claude tokens "
        "and are never subtracted from them. Not billing data, not remaining Claude quota."
    )


def is_sha256(v: str) -> bool:
    return bool(_SHA256_RE.match(v))
