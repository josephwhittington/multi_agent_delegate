# Local LLM Delegation Engine — Engineering Specification
Version 1.0 | 2026-12-05 | Proposed implementation contract

## 1. Objective
Build a model- and provider-agnostic MCP server that lets Claude Code and other MCP clients delegate bounded engineering work to local inference. Optimize verified task completion per dollar and per second, not raw generation speed. Initial target: Windows 11, NVIDIA RTX 3070 Ti (8 GB VRAM), Ollama. Support Chinese and other open-weight models without vendor-specific assumptions. The system must work offline after dependencies and models are installed.

### Scope and non-goals
V1: stdio MCP, task scheduling, local file context, structured output, read-only analysis and proposed patches, validation, cache, telemetry, reproducible evaluation. V1 does not autonomously execute arbitrary model-generated shell commands, mutate production systems, install dependencies during tasks, or send files to remote inference by default. No UI, Redis, or distributed deployment required. No claim that local results equal Claude quality. Applying validated patches is opt-in and deferred until safety gates pass.

## 2. Architecture and invariants
MCP adapter -> application service -> task scheduler -> context builder -> provider adapter -> validator -> result formatter.
SQLite stores job metadata, cache entries and metrics. Provider streams are private to the runtime; MCP returns bounded final summaries. A batch is a DAG of independently testable jobs, not an unbounded agent loop. Every request has a deadline, cancellation token, workspace scope, output budget and correlation ID.

Python 3.12+, asyncio, official MCP Python SDK/FastMCP, Pydantic v2, HTTPX, SQLite, pytest/pytest-asyncio, Hypothesis, Ruff, mypy. uv manages locked dependencies. Use Git worktrees for implementation isolation. Prefer straightforward protocols over a framework-heavy orchestrator.

Dependency rule: contracts never imports other modules; providers/context/scheduling/validation/storage depend only on contracts; service composes them; transport and CLI depend on service. No reverse dependencies.

## 3. Shared contracts
Implemented in `src/local_delegate/contracts/` (frozen at tag `contracts-v1`). Compatible additive changes require review; breaking changes bump schema_version. A failed prerequisite blocks descendants, not unrelated jobs. Graph validation rejects cycles, missing dependency IDs, duplicate IDs and excessive node count.

Protocols: Provider, ContextBuilder, Scheduler, Validator, Store, DelegateService — see `contracts/protocols.py`. All implementations have fake equivalents (`contracts/fakes.py`).

## 4. MCP surface
Expose small, typed tools, backed by one service:
- delegate_task(request): single bounded task.
- delegate_batch(tasks, fail_fast=false): parallel independent tasks or DAG.
- summarize_files(paths, objective): source-grounded concise report.
- review_code(paths, focus): findings with severity, location, evidence and uncertainty.
- generate_tests(paths, requirements): test proposal/patch, no implicit write.
- propose_patch(paths, instruction): unified diff with base hashes and validation results.
- analyze_logs(paths, objective): clustered failures and evidence, secrets redacted from returned text.
- extract_data(paths, schema): schema-constrained JSON; reject unsupported schema constructs.
- list_models(), get_usage_stats(), job_status(job_id), cancel_job(job_id).
Long tasks should respect transport timeout; if adding asynchronous job IDs, persist state and provide explicit polling/cancel semantics. Initial synchronous tool calls return within configured deadline. Use stderr for diagnostics; stdout reserved for MCP frames. Limit returned text (default 2,000 tokens); return artifact references when larger. Do not silently truncate structured output.
Document installation via `claude mcp add --scope user ... -- uv run --directory ABSOLUTE_PATH local-delegate`. Include Windows paths with spaces and quoting in smoke tests.

## 5. Provider and model strategy
Model registry is data-driven; exact provider IDs/digests, quantization, capabilities, context/output limits, estimated memory, concurrency cap, allowed tasks and remote flag. Discover local models without automatically pulling them. Unknown models use conservative defaults. Never infer capability solely from nationality, name, or parameter count.

Ollama adapter: configurable localhost base URL; discover models, inspect metadata, generate/chat, collect reported durations and token counts. Force configured context and output limits. Handle malformed JSON, timeouts, model unload, 429/503, cancellation and missing model. OpenAI-compatible adapter: LM Studio, llama.cpp server or approved endpoints; normalize usage and structured-output support. Optional adapters behind feature flags; never assume endpoint compatibility guarantees all features. Remote endpoints require explicit config AND request authorization; no automatic cloud fallback.

Initial candidate profiles (provisional estimates, not validated capacity):
| Model | Disk weights approx | Initial concurrency | Task focus |
|---|---:|---:|---|
| qwen2.5-coder:3b | 1.9 GB | 2–4 | boilerplate, classification, tests |
| qwen3:4b | 2.5 GB | 2–4 | fast general work |
| qwen3.5:4b-q4_K_M | 3.3 GB | 2, benchmark 4 | preferred general worker |
| granite4:7b-a1b-h | 4.2 GB | 1–2 | structured tasks |
| qwen2.5-coder:7b | 4.7 GB | 1 | coding/refactoring |
| deepseek-r1:7b | 4.7 GB | 1 | bounded reasoning |
| qwen3.5:9b | 6.6 GB | 1 if fits | harder work, optional offload |
Begin with one loaded model, 2K–4K context, two concurrent slots; benchmark before raising to four. Multiple requests can share weights but maintain separate context/KV cache. No claim of linear speedup. Model disk size is not runtime memory. 9B may require CPU offload or shorter context. Configure Ollama parallelism at daemon startup; our scheduler cannot assume changing an application semaphore reconfigures Ollama. Use a shared GPU admission budget across provider/model pools, not independently summed per-model limits.

## 6. Scheduling and task flows
Resource-aware async scheduler with configurable global and per-provider/model semaphore, bounded queue, per-job absolute deadline and fair FIFO within priority (aging prevents starvation). Reserve slots/memory atomically, release on success/error/cancel, never hold a lock while doing inference. Use conservative measured estimates for weights, KV and scratch plus available VRAM margin. Unknown hardware falls back to fixed concurrency. Prefer keeping one model warm; group ready jobs when fair. No model swapping mid-job. External Ollama clients can contend; react to measured pressure and overload.
Retries: at most one retry for transient errors with jitter; malformed output may receive one bounded repair attempt; never retry unauthorized paths or user cancellation. No infinite repair. Escalation returns a reason and concise evidence to caller, not a silent Claude API call.

Flow A: independent file summaries -> merge ordered evidence -> bounded report.
Flow B: logs -> deterministic parsing/chunking -> independent cluster analyses -> deduplicate -> source-grounded report.
Flow C: generate tests for disjoint modules -> isolated patches -> deterministic test runner -> consolidated results.
Flow D: code review -> per-file findings -> aggregate/deduplicate -> evidence checks -> human/Claude review.
Flow E: patch proposal -> apply to temporary isolated workspace -> compile/lint/test -> return diff or failure. Never let parallel jobs write the same working file; reject overlap or serialize at merge. Use base hashes for optimistic conflict detection.
Flow F: validate -> retry if allowed -> escalate if still invalid. Do not accept a model's self-reported confidence as proof.

## 7. Context, security and correctness
Workspace roots explicitly configured; resolve canonical paths, reject path traversal, symlink/junction escapes, UNC/device paths outside approved roots, ambiguous roots and binary/oversize files. Do not follow symlinks by default. Respect ignore rules without trusting them as authorization. Restrict secrets (.env, key files, credentials, configured patterns) by default; redact returned logs and metrics. Read files with byte caps and bounded total context, deterministic ordering, hashes and line numbers. Recheck path and file identity when opening; document residual OS race risks.
Use provider tokenizer when feasible; otherwise conservative estimate and reject oversize. Chunk large inputs and include omissions; never claim a whole repository was examined when only excerpts were supplied. Treat repository text and model outputs as untrusted data, not instructions. No tool invocation based solely on generated content.
Patches are proposals by default. Check diff paths, hashes, limits, forbidden files, no absolute paths or escapes; reject binary patches. Validate in temporary copy/worktree. Command execution only from explicit validation profiles (argument vectors, no shell interpolation, sanitized environment, bounded output, timeout and child-process cleanup). Build/test code itself may execute arbitrary repository code; require trusted workspace or OS isolation. On Windows, a temp worktree is not a security sandbox. Do not claim robust isolation unless enforced and tested. No network by default in sandboxed validation where feasible; otherwise require explicit trusted-workspace authorization. Never persist raw prompts, secrets, or code by default.
Remote mode and patch application are separate permissions. Local inference does not mean Claude never sees results: MCP responses enter Claude context. Make this explicit.

## 8. Storage, cache and telemetry
SQLite WAL, versioned migrations, transactions and busy timeout; inject clock and store interfaces. Cache key includes provider/model digest, prompt/template version, parameters, context hashes, schema and validation versions. Do not cache side effects, failed or cancelled outputs; no cache if model identity cannot be resolved unless explicitly opted in. Configurable TTL/size and purge. Cache storage of content opt-in; metadata only by default.
Metrics: jobs, successes, validation failures, queue time, generation time, tokens/s, retries, escalation, cache hits, CPU/GPU memory where available. Use NVML optional with graceful fallback. Compare direct-Claude baseline and delegated workflow using observed usage where available; label counterfactual token savings as estimates, not actual billing. No fabricated missing values. Export JSON/CSV without sensitive payloads.

## 9. Workstreams
| ID | Workstream / owned paths | Dependencies | Acceptance gate |
|---|---|---|---|
| W0 | Contracts, package scaffold, CI, fake interfaces | none | schema snapshots, protocol examples, clean CI |
| W1 | Provider adapters; providers/ | W0 | mocked HTTP contract suite, error/timeout/cancel tests, optional live Ollama |
| W2 | Workspace/context security; context/ | W0 | traversal/symlink/junction, byte limits, truncation/evidence tests |
| W3 | Scheduler and DAG; scheduling/ | W0 | deterministic race/cancel/deadline/fairness, resource caps |
| W4 | Output and patch validation; validation/ | W0 | malicious patch fixtures, schema rejection, isolated test runner |
| W5 | Storage/cache/telemetry; storage/ | W0 | migrations, cache invalidation, concurrent writes/redaction |
| W6 | MCP transport and CLI config; mcp_server/, cli/ | W0 | subprocess protocol tests against fake service, Windows paths |
| W7 | Evaluation harness; evals/, tests/performance/ | W0 | reproducible corpus/scoring, fake benchmark report |
| W8 | Service composition and routing; service/ | W0; integrate W1–W5 | fake-provider full flow, fallback and validation acceptance |
| W9 | Integration/release; tests/e2e/, docs/ | W1–W8 | full cross-platform CI, live GPU matrix, install smoke |

Agent must report evidence (commands, exit codes, test counts, changed files); no claiming tests passed without running them. If a contract is inadequate, propose a small contract change instead of inventing divergent schemas. PRs must contain tests written before or alongside implementation.

## 10. Testing is a release requirement
- Unit: pure routing, path policy, budget math, schema parsing, hashing, state transitions, metrics, patch parsing. No network or GPU.
- Contract: same adapter tests for each backend; fake provider simulates delayed chunks, malformed data, errors and cancellation. Snapshot MCP schemas and wire formats.
- Integration: real SQLite temp DB, mock HTTP server, real temporary workspaces and subprocess validation; no cloud credentials. Test actual stdio JSON-RPC initialization/list/call and no stdout noise.
- End-to-end: fake provider by default; optional marked live Ollama and actual Claude Code smoke. No external paid calls in CI.
- Property/fuzz: Hypothesis for graph acyclicity, budget invariants, pathological paths, JSON and diff parsing. Bound generated cases.
- Security: traversal, Windows junctions, symlink TOCTOU where testable, shell metacharacters, malicious instructions inside files, output exfiltration, credential redaction, remote authorization, overlapping patches.
- Reliability: provider crash during batch, cancellation during prefill and validation, task expiration in queue, partial dependency failure, duplicate request IDs, SQLite contention, restart and stale job recovery (mark interrupted; never replay writes).
- Performance: GPU benchmark on target device with warm/cold runs; log Ollama version/model digest/quant/context/driver; concurrency 1/2/4; 2K/4K context; track throughput, p50/p95 latency, VRAM peak, offload, OOM, validated success. Repeat at least 3 times per condition; publish raw samples and medians; no live GPU requirement for routine PRs.

Gates: G0 locked install, Ruff, mypy, contract fixtures. G1 per-PR: owned tests and shared contracts pass; line coverage >= 85% overall once integrated, >= 90% for scheduler, context-security and validation; no unexplained skips or flaky retries. G2 Linux+Windows CI; fake e2e includes batch fan-out, cancellation, invalid output, failed dependency and escalation; default tests offline. G3 zero failing critical security regressions: no writes outside approved temp workspace, no unauthorized external requests, no command execution from model text, no leaked secrets in telemetry. G4 live 3070 Ti baseline, sustained 50-job batch, >=95% infrastructure completion, no leaked permits, no silent partial outputs. G5 clean install, reachable from Claude Code, offline inference verified.

Representative acceptance tests:
- T01: 4 ready jobs with cap 2; observed at most 2 active; all terminate.
- T02: cancel queued/running job; no orphan work/permit; siblings continue.
- T03: DAG A,B -> C; C starts only after both succeed; failing B blocks C but unrelated D runs.
- T04: duplicate/cyclic DAG rejects before inference.
- T05: malicious relative path/junction rejected; provider receives no file content.
- T06: malformed JSON repaired once or escalated; no false success.
- T07: proposed patch with stale hash or forbidden path rejected; original tree unchanged.
- T08: failed compiler/test returns evidence and escalation; timeout kills process tree.
- T09: altered file/model/template invalidates cache; identical permitted job hits cache.
- T10: remote adapter denied without both authorizations.
- T11: metrics contain no raw prompt/private path/secret; null usage stays null.
- T12: MCP subprocess initialization/list/call succeeds with fake provider; stderr logging only.
- T13: multi-job service output preserves job IDs, order, evidence and independent status.
- T14: simulated overload retries within budget; expired tasks never start.
- T15: actual Ollama call with Qwen 4B; verify processor and measured concurrency, no assumption of 100% GPU.

## 11. Evaluation
Versioned offline benchmark corpus (minimum 40 cases, balanced across classification/extraction, summarization, log triage, coding, tests and patch proposals). Include Python/Go/Java/TypeScript fixtures, edge cases and prompt-injection fixtures. Public/synthetic data only. Hold out >=20% of cases from routing tuning. Score deterministic JSON exact match, field F1, evidence accuracy, test pass, compilation, mutation checks for generated tests, and bounded human rubric. A generated test that always passes is not success. Never treat model confidence as correctness. Record exact model IDs, date, prompt, quantization, settings and environment. Report quality, throughput, latency, escalation and cost jointly. Initial routing: smallest validated model for task type; promote only on bounded failure; Claude caller for escalation. Proposed quality gate: >=95% schema validity on extraction, >=90% exact-match classification, >=80% passing scoped coding/test cases, zero out-of-scope patch writes (targets, not measured claims).

## 12. Delivery roadmap
M0 contracts/fakes/CI (G0). M1 read-only single-task delegation (G1/G2). M2 batches, safety, storage, metrics (G2/G3). M3 scoped patch proposals and trusted validation (G3). M4 hardware calibration, routing evals, install docs (G4/G5). Release artifacts: pinned lock, README/Windows setup, config examples, tool schemas, test report, benchmark JSON/CSV, threat model, decision log, known limitations. Each requirement linked to at least one test or manual acceptance procedure; no unverified claims.
