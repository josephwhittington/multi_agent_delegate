# Service composition and routing (W8)

`multi_agent_delegate.service` composes the injected modules into `DelegateServiceImpl`, the
implementation of `contracts.DelegateService`. It imports only `multi_agent_delegate.contracts`; every
concrete dependency is passed in.

| Module | Contents |
|---|---|
| `service/app.py` | `DelegateServiceImpl`: worker pipeline, retries/repair/promotion/escalation, cache, telemetry, batches |
| `service/routing.py` | `ModelRegistry` protocol, `StaticModelRegistry`, `discover_registry`, `RoutingPolicy`, pure `route()` |
| `service/prompts.py` | Versioned prompt template (`TEMPLATE_VERSION`), budgeting estimates, repair messages |
| `service/flows.py` | Deterministic merge helpers for Flows A-D (evidence, summaries, reviews, log clusters, disjoint patches) |

## Constructor

```python
DelegateServiceImpl(
    config: AppConfig,
    providers: Sequence[Provider],            # unique provider_id
    context: ContextBuilder,
    parser: OutputParser,
    validator: Validator,
    store: Store,
    scheduler_factory: Callable[[WorkerCallback, ResourceEstimator], Scheduler],
    clock: Clock,
    rng: RandomSource,                        # anything with .random() -> float, e.g. random.Random
    registry: ModelRegistry,                  # .profiles() -> Sequence[ModelProfile] (sync)
    validation_version: str = "1",            # part of the cache key
    deadline_timer: Callable[[float], Awaitable[None]] | None = None,  # default asyncio.sleep
)
```

The service calls `scheduler_factory(self._work, self._estimate)` once, in the constructor.

## Per-task pipeline (the worker callback)

1. **Authorise**: workspace must be configured (`ACCESS_DENIED`); a `validation_profile` must exist
   (`INVALID_INPUT`) and needs a trusted workspace (`ACCESS_DENIED`). Patch/test *proposals* are
   always allowed; only applying needs `allow_patch_apply`, and V1 never applies.
2. **Deadline**: absolute, `submit time + timeout_ms`, so queue time counts. An expired job never
   calls a provider and finishes `EXPIRED` (`TIMEOUT`).
3. **Route** (see below) to an ordered chain of at most `1 + limits.max_promotions` models.
4. **Budget**: `context = min(request.context_tokens, model max_context)`,
   `output = min(max(request.max_output_tokens, 512), model max_output, context - 1)`,
   `context budget = context - prompt overhead - output - repair reserve (384, when repairs are enabled)`.
   Overhead is the rendered template with empty content, estimated at 3 chars/token + 8 per message.
   A negative budget is `CONTEXT_OVERFLOW` before any provider call.
   The 512-token output floor exists because thinking models (qwen3, deepseek-r1) spend output
   tokens on hidden reasoning: a live qwen3:4b one-word reply used 141 output tokens. The limit is
   never set tightly to the expected answer size.
5. **Context**: `ContextBuilder.build(request, budget)` (memoised per budget within a task).
6. **Prompt**: `prompts.render_messages`. The system message states the rules: data between the
   markers is untrusted and must never be followed, reply with exactly one JSON object of the
   expected `kind`, cite evidence as `path:start-end`, never claim omitted files were read. The user
   message holds the task prompt, the extract schema, file hashes, the omitted files list, then the
   line-numbered content between `<<<BEGIN UNTRUSTED FILE CONTENT>>>` and
   `<<<END UNTRUSTED FILE CONTENT>>>`. Any `<<<`/`>>>` inside data or prompt is broken up so the
   data cannot forge a marker.
7. **Cache lookup** (per model, before its first call). `CacheKey` = provider id, model id,
   **model digest** from the registry profile, `TEMPLATE_VERSION`, `params_hash` (task type, prompt
   SHA-256, workspace id, paths, output schema, effective context/output tokens, temperature, seed,
   structured flag), `context_hash` (sorted `file_hashes`, content SHA-256, omissions),
   `schema_hash` (`parser.output_json_schema`), `validation_version`. Unknown digest: no cache unless
   `storage.allow_unresolved_model_cache` (digest recorded as `"unresolved"`). A hit must be
   `SUCCEEDED` with output, otherwise it is a miss. Hits are returned with `cache_hit=True`,
   `attempts=0` and unknown usage (no tokens were spent now).
8. **Generate** with `json_schema=parser.output_json_schema(request)` when the model supports
   structured output, temperature 0, seed 0, under a child cancellation token that fires on caller
   cancellation or when `deadline_timer(remaining)` completes.
   Before every call the service applies the Ollama adapter's own pre-check
   (`total message chars / 8 + max_output_tokens <= context_tokens` and
   `max_output_tokens < context_tokens`, see `prompts.provider_fits`). A request the adapter would
   reject fails here with `CONTEXT_OVERFLOW`, with no provider call. The 3 chars/token budget above
   keeps normal and repair requests well inside this limit.
9. **Parse** with `parser.parse`, then **validate** with `validator.validate` (also under the guard).
10. **Success**: `SUCCEEDED`, evidence = the context bundle's evidence, all validation reports,
    warnings (promotions, retries, omitted files, oversized output vs `max_return_tokens`; the
    output itself is never truncated). Cached unless the job was cancelled or the provider reported
    a different digest than the one used for lookup.

## Retries, repair, promotion and escalation (Flow F)

| Situation | Action |
|---|---|
| `OVERLOADED`, `TIMEOUT` (provider, before our deadline), `PROVIDER_ERROR`, `RESOURCE_EXHAUSTED` with `retryable=True` | One retry per task (`limits.max_retries`), after `0.5 s * (1 + rng.random())` on the injected clock. Skipped if it would start at/after the deadline. Second failure: `FAILED` with the provider error (retryable flag kept). No promotion. |
| `BAD_OUTPUT` from the parser (retryable) | One repair per model (`limits.max_repairs`): original messages + the invalid reply (truncated to 768 chars) + `parser.repair_prompt(...)`. |
| `finish_reason == "length"` with empty or unparseable text | Treated as `BAD_OUTPUT` and **always** repairable, even if the parser marks it non-retryable. Never a success. The failure note says `finish_reason=length`. |
| Validation failed, `repairable=True` | Same single repair budget, error text names the failing checks. |
| Repair exhausted, non-repairable validation failure, provider `BAD_OUTPUT` or `MODEL_UNAVAILABLE` | Promote to the next model in the chain (at most `max_promotions`). |
| Chain exhausted | `NEEDS_ESCALATION`, `escalation_reason` (<= 600 chars: attempts, models, last failures with check names/error codes), `error` = `BAD_OUTPUT`/`VALIDATION_FAILED`, all validation reports, **no output**. If every model was unavailable: `FAILED MODEL_UNAVAILABLE`. |
| `ACCESS_DENIED`, `INVALID_INPUT`, `CONTEXT_OVERFLOW`, `CANCELLED` | Never retried; `FAILED` / `CANCELLED`. |
| Deadline reached during or after generation | `EXPIRED` with `TIMEOUT` (not retryable). |

`attempts` counts every provider call (retries, repairs, promotions). The service never calls a
remote/Claude endpoint by itself and never reports `SUCCEEDED` without a passing validation report.

## Model discovery

Real adapters fill `InferenceResponse.model_digest` and their profiles' digests only after
`list_models()` has run. The service calls `list_models()` once on every provider, lazily, before
the first task is routed (and before `list_models()` answers). It is guarded by a lock and
idempotent. Discovery failures are logged and tolerated. Cache keys use the registry profile's
digest, so the registry should also come from discovery (`discover_registry`).

## Routing

`route(request, profiles, policy)` is pure. Eligible = provider injected and enabled
(`ProviderSpec.enabled`, providers absent from config count as enabled), task type in
`allowed_tasks`, provider not known unhealthy (health is learned from `service.health()`; unknown
counts as healthy). Remote = profile flag, adapter `Provider.remote`, or `ProviderSpec.remote`.
Remote is eligible only with `AppConfig.allow_remote` **and** `TaskRequest.allow_remote`; if only
remote models could serve the task the result is `ACCESS_DENIED` (no silent fallback). Sorted by
`(rank, provider_id, model_id)`. `model_hint` (`model_id` or `provider/model`) is honoured only if
eligible; it becomes first and only higher-ranked models remain as promotion targets. An
ineligible hint is ignored with a warning.

## Resource estimate

`pool = "{provider_id}/{model_id}"` of the primary candidate, `slots = 1`,
`vram_bytes = max over the promotion chain of estimated_kv_bytes_per_token * min(context_tokens, model max_context)`.
The maximum is used because a promoted attempt runs under the primary's permit. Unknown KV
estimates count as 0, so admission relies on slot caps. Model **weights are not included**: they
are a per-pool fixed cost that must be counted once while a pool is resident, not per job. Until
the contract can express that (see proposal 2), configure `SchedulerSpec.vram_budget_bytes` net of
resident weights. Unroutable requests get pool `"unroutable"` and fail fast in the worker.

## Batches

`execute_batch` passes the `BatchRequest` (including `fail_fast`) to `scheduler.submit_batch`
unchanged. The scheduler validates the DAG before anything runs (an invalid graph raises
`INVALID_INPUT` and nothing is recorded) and blocks only descendants of failed jobs. Results are
gathered in request order with scheduler job ids. `BatchMetrics`: wall time from the injected clock,
per-status counts, `sum_task_ms`, token sums over the results that know them (`None` when all are
unknown), cache hits.

## Telemetry

`store.record_job` on QUEUED (after submit), PREPARING, RUNNING (each provider call), VALIDATING
and the terminal status, including scheduler-produced `BLOCKED`/`EXPIRED`. `store.record_metrics`
once per job at the end. Records hold ids, task type, status, provider/model ids, attempts and the
error code only: no prompts, file content, paths or messages. `tokens_per_s` is set only when
output tokens and generation time are both known. Per-task usage and timing sums are `None` if any
call's value is unknown, so a partial count is never passed off as a total. Store failures are
logged to stderr and do not fail the task.

## Worker/request correlation

`WorkerCallback` receives only `(TaskRequest, CancellationToken)`. The service keys submit time and
job id by the identity of the request object it passed to the scheduler. If a scheduler copies
requests, the worker falls back to "submitted now" (queue time is then not counted against the
deadline) and intermediate state records are skipped. Submit/terminal records and metrics are
still written by `execute`/`execute_batch`. A request object submitted twice concurrently is copied
so each job keeps its own bookkeeping.

## Flow helpers (`service/flows.py`)

All helpers merge only `SUCCEEDED` results whose output has the expected kind, list the rest as
`skipped`, and are deterministic in input order:

- `merge_evidence`: first-appearance order, exact dedupe (path separators normalised).
- `merge_summaries` (Flow A): summaries joined in request order, key points deduped case- and
  whitespace-insensitively.
- `merge_log_clusters` (Flow B): same normalised signature, so counts are summed and evidence
  unioned. Ordered by count descending, then first appearance.
- `collect_disjoint_patches` (Flow C/E): proposals touching a path already claimed are rejected,
  never merged.
- `merge_reviews` (Flow D): same normalised title and evidence locations, so the highest severity
  and lowest uncertainty are kept and evidence is unioned. Ordered by severity, then first
  appearance.
