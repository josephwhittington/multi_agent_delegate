# Implementation progress — Multi Agent Delegate (formerly local_delegate)

Spec: Local LLM Delegation Engine v1.0 (2026-12-05). Integrator: main session. Updated on every merge.

Status legend: ⬜ not started · 🟨 in progress · ✅ gate passed (evidence below) · ❌ failed · ⏸ not runnable here

## Workstreams
| Stream | Branch | Status | Acceptance evidence | Blockers |
|---|---|---|---|---|
| W0 contracts/scaffold/CI | main | ✅ | G0: uv sync --locked 0; ruff check 0; ruff format --check 0; mypy --strict 0 (17 files); schemas --check 0; pytest tests/contract 83 passed (after config/parser additions) | — |
| W1 providers | feature/W1 → main | ✅ merged | Integrator rerun on main (W1+W5): ruff 0, format 0, mypy 0 (29 files), schemas 0, pytest 365 passed / 1 live deselected; providers+storage coverage 99%. Agent: providers 98%; live T15 1 passed. | none |
| W2 context security | feature/W2 → main | ✅ merged | Integrator rerun on main (W1,W2,W3,W5,W6,W8): ruff 0, format 0, mypy 0 (48 files), schemas 0, pytest 954 passed / 1 skipped (8.3 short names disabled on F:, legitimate) / 1 live deselected; overall coverage 98% (4840 stmts). | none |
| W3 scheduler/DAG | feature/W3 → main | ✅ merged | Integrator rerun on main (W1+W3+W5): ruff 0, format 0, mypy 0 (32 files), schemas 0, pytest 438 passed; scheduling coverage 98%; scheduler suite 3x repeat 73 passed each. | none |
| W4 validation | feature/W4 → main | ✅ merged | Integrator rerun on main (all but W7, contracts v1.1): ruff 0, format 0, mypy 0 (53 files), schemas 0, pytest 1259 passed / 1 skipped / 1 live deselected; overall coverage 98% (6115 stmts). | none |
| W5 storage/telemetry | feature/W5 → main | ✅ merged | Integrator rerun on main after merge: ruff 0, format 0, mypy 0, schemas 0, pytest 192 passed, storage coverage 99% (464 stmts, 0 missed). Agent also ran a fault-injection check proving T11 can fail. | none |
| W6 MCP/CLI | feature/W6 → main | ✅ merged | Integrator rerun on main (W1+W3+W5+W6+W8): ruff 0, format 0, mypy 0 (41 files), schemas 0, pytest 676 passed / 1 live deselected; overall coverage 98% (4177 stmts). | none |
| W7 evaluation | feature/W7 → main | ✅ merged | Integrator rerun on main (all streams): ruff 0, format 0, mypy src 0 (54) + mypy evals 0 (20), schemas 0, pytest 1398 passed / 1 skipped / 1 live deselected, coverage 98%; corpus validator 0 (48 cases, 17 holdout, 8 injection, 5 edge). | none |
| W8 service/routing | feature/W8 → main | ✅ merged (on fakes) | Integrator rerun on main (W1+W3+W5+W8): ruff 0, format 0, mypy 0 (36 files), schemas 0, pytest 558 passed / 1 live deselected; service coverage 98%. Real-module wiring (build_service) pending. | none |
| W9 integration/release | main | ⬜ | | |

## Gates
| Gate | Status | Evidence |
|---|---|---|
| G0 install/lint/types/contracts | ✅ | 2026-12-05, Windows, see W0 row |
| G1 per-PR tests + coverage | ⬜ | |
| G2 Linux + Windows CI | ⏸ Linux / ✅ Windows local | Repo is local only; workflow exists but has not run on Linux. Windows runs locally. |
| G3 security | ✅ (local) | 2026-12-05: 155 security-focused tests pass (T05/T07/T08/T10/T11, e2e secrets/injection/escape/remote/untrusted), 1 legit skip (8.3 names off on F:). Static scan: no shell=True/eval/exec/pickle; one spawn site (validation runner, config argv, no shell) + taskkill; one HTTP client (providers, loopback enforced unless remote flag). ruff S clean except S101 type-narrowing asserts (none guard a security boundary). Known non-enforced item: allow_network=False for validation profiles (documented). |
| G4 live 3070 Ti | ⬜ | |
| G5 clean install / Claude Code | ⬜ | |

## Acceptance tests T01–T15
| Test | Owner | Location | Status |
|---|---|---|---|
| T01 cap 2 of 4 | W3 | tests/unit/scheduling/test_scheduler.py::test_T01_* | ✅ |
| T02 cancel queued/running | W3 | tests/unit/scheduling/test_scheduler.py::test_T02_* | ✅ |
| T03 DAG ordering/blocking | W3 | tests/unit/scheduling/test_scheduler.py::test_T03_* | ✅ |
| T04 duplicate/cyclic DAG | W3 | tests/unit/scheduling/test_scheduler.py::test_T04_* | ✅ |
| T05 traversal/junction | W2 | tests/security/context/test_t05_access.py::test_t05_* (31 hostile paths + real junction, spy proves zero opens) | ✅ |
| T06 malformed JSON repair/escalate | W4/W8 | tests/unit/validation/test_parser.py::test_T06_* + tests/integration/service/test_pipeline.py::test_T06_* | ✅ |
| T07 stale hash / forbidden patch | W4 | tests/security/validation/test_patch_safety.py::test_T07_* (22 malicious fixtures, tree byte-identical) | ✅ |
| T08 failing test + timeout kill | W4 | tests/security/validation/test_runner.py::test_T08_* (grandchild PID verified dead) | ✅ |
| T09 cache invalidation | W5/W8 | tests/integration/storage/test_cache.py::test_T09_* (store side) | 🟨 store ✅, service pending |
| T10 remote denied | W1/W8 | tests/unit/providers/test_policy.py::test_t10_all_flag_combinations (8 combos) | 🟨 provider ✅, service pending |
| T11 metrics redaction | W5 | tests/integration/storage/test_metrics_redaction.py::test_T11_* | ✅ |
| T12 MCP subprocess | W6 | tests/integration/mcp_server/test_stdio_subprocess.py::test_T12_* (fake service, path with spaces + apostrophe) | ✅ |
| T13 batch output ordering | W8 | tests/integration/service/test_batch_retry_cancel.py::test_T13_* | ✅ (fakes) |
| T14 overload retry, expiry | W3/W8 | tests/unit/scheduling/test_scheduler.py::test_T14_* (expiry) | 🟨 expiry ✅, service retry pending |
| T15 live Ollama Qwen 4B | W1/live | tests/integration/providers/test_live_ollama.py (-m live) | ✅ 1 sample: Ollama 0.40.21, qwen3:4b Q4_K_M, size_vram==size (gpu_fraction 1.0), ~147 tok/s single request, 2048 ctx. One sample, not a benchmark. |

## Environment
- Windows 11 Pro, RTX 3070 Ti 8 GB, NVIDIA driver 610.88
- uv 0.13.13, CPython 3.12.16
- Ollama installed; pulled `qwen3:4b` (2.5 GB), `qwen2.5-coder:3b` (1.9 GB)

## Log
- 2026-12-05 W0: contracts, fakes, boundary test, schemas, CI written. G0 passed locally on Windows (74 contract tests).
- 2026-12-05 W0 amendment before any worker started: added AppConfig, OutputParser protocol, DelegateService.health/aclose, ServiceFactory, service.build_service placeholder. G0 rerun: all 0, 83 contract tests.
- 2026-12-05 Wave 1: worktrees ../local_delegate-W1..W8 created from contracts-v1 (401b6ca); 8 background agents launched, one per stream.
- 2026-12-05 Merged W5 (2d4d590). Integration notes: service must call `SqliteStore.recover_interrupted()` once at startup; `put_cache` refusals are silent (protocol has no signal); optional proposal: add `purge_cache`/`recover_interrupted` to Store protocol. pynvml not installed — GPU probe tested only against a fake module.
- 2026-12-05 Merged W1 (fb19016). Pending contract proposals (to batch into contracts v1.1 at integration): ModelProfile.source (provisional marking), InferenceRequest.deadline_ms, InferenceResponse.thinking_tokens. Finding: qwen3 thinking tokens count against num_predict (141 output tokens for a 1-word reply) — W8 routing/budgets must account for this. Integration: call list_models() at startup so model_digest is populated (cache depends on it).
- 2026-12-05 Merged W3 (207cec1). Proposal: ResourceEstimate.pool_base_vram_bytes (handled locally via pool_base_vram). Service tests with auto-advancing FakeClock should use deadline_timers=False, cancel_grace_s=None.
- 2026-12-05 PAUSED (usage limit). Running agents W2, W4, W6, W7, W8 stopped; their branches keep whatever they committed. Resume: inspect each feature branch (git log contracts-v1..feature/Wn), relaunch or finish the stream, then verify + merge W2, W4, W6, W8, W7; then contracts v1.1 (pending proposals above), build_service wiring, W9, G3–G5.
- 2026-12-05 RESUMED: W2, W4, W6, W7, W8 agents resumed from their saved context and existing worktree changes.
- 2026-12-05 Merged W8 (78ceb96). Service side of T09/T10/T14 passes on fakes. Thinking-token floor (512), length→BAD_OUTPUT, provider preflight mirroring and lazy list_models discovery implemented. Contract proposals: Validator.version, ResourceEstimate.pool_fixed_vram_bytes (same as W3's), optional JobContext for WorkerCallback. Wiring dependency: scheduler must pass the identical TaskRequest object to the worker.
- 2026-12-05 Merged W6 (bbaf52d). Locked mcp is 2.3.0: FastMCP renamed to mcp.server.mcpserver.MCPServer. Config loader currently duplicated (mcp_server/config.py + byte-identical cli/config.py mirror, enforced by test) — contract v1.1 will move it into contracts. install-snippet quoting verified in real powershell.exe and cmd.exe.
- 2026-12-05 Merged W2 (1318688). Real symlinks and junctions exercised on this host. Residual risks (Windows TOCTOU without O_NOFOLLOW, hard links, growing log files) documented in docs/context.md.
- 2026-12-05 contracts v1.1 (additive, schema_version stays 1.0): config loader moved to `contracts/config_loader.py` (removes duplicated mcp_server/cli copies + mirror test); `OmittedItem.reason` gains "duplicate" (path aliases no longer reported as "ignored"). Gates: ruff 0, format 0, mypy 0 (47 files), schemas 0, pytest 953 passed / 1 skipped / 1 live deselected.
  Deferred proposals (not needed for correctness; handled locally): ModelProfile.source (W1 registry tracks provisional), InferenceRequest.deadline_ms (service cancels via token at deadline), InferenceResponse.thinking_tokens, Validator.version (service ctor arg), ResourceEstimate.pool_fixed_vram_bytes (W3 pool_base_vram), WorkerCallback JobContext (request identity preserved by W3 — verified).
- 2026-12-05 Merged W4 (3a74d0b). Residual risks: temp copy is not a sandbox and allow_network=False is NOT enforced (profiles run only for trusted workspaces); brief Job Object assignment race on Windows; test output not redacted; POSIX kill path unverified locally (Linux CI not run).
- 2026-12-05 Integration: real `build_service` (service/factory.py) wires W1 providers + registry, W2 context, W3 scheduler (pool caps = min(concurrency_cap, server_parallel), resident weights per pool), W4 parser/validator, W5 store (recover_interrupted at startup). Placeholder tests replaced by offline real-service tests (provider pointed at closed port 127.0.0.1:9). Gates: ruff 0, format 0, mypy 0 (54 files), pytest 1259 passed / 1 skipped / 1 live deselected, coverage 98%.
- 2026-12-05 Live smoke (manual, not a benchmark): build_service against Ollama 0.40.21. Routing picked qwen2.5-coder:3b (rank 0). summarize/review_code on a 7-line file succeeded with grounded evidence (path, lines 1-7, sha256); `.env` was withheld (warning "files not examined: .env (secret)"). Cold first call 39 s (model load); warm calls 0.3–1.4 s. `ollama ps`: qwen2.5-coder:3b 2.2 GB, 100% GPU, ctx 4096. Quality note: the review put the divide-by-zero issue in `summary` but returned zero `findings` — validator accepts empty findings; to be measured by W7 evals, not assumed.
- 2026-12-05 W9 offline e2e (tests/e2e/test_flows.py, 11 tests, 3x repeat stable): flows A (MCP batch fan-out, pool cap honoured), D (fabricated evidence rejected), E (patch validated in temp copy with trusted profile; untrusted never executes; original byte-identical), F (repair, bounded escalation), failed dependency blocks only descendants, cancellation releases permits, secrets/injection/paths absent from provider input and SQLite files, path escape rejected before provider, remote never used unauthorised. Found + fixed during integration: registry ranked equal-rank unknown models alphabetically (could pick a larger model first) → now smaller known weights first.
- 2026-12-05 Merged W7 (fa5d16c). Proposals deferred: Provider.unload (bench talks to Ollama directly in live mode), loaded-model sizes in ProviderHealth, permit occupancy in metrics, TaskRequest.temperature. `allow_patch` is unused by every component (V1 never applies patches) — consistent with W7's use.
- 2026-12-05 Renamed project to **Multi Agent Delegate**: distribution `multi-agent-delegate`, package `multi_agent_delegate`, commands `multi-agent-delegate` / `multi-agent-delegate-cli`, env vars `MULTI_AGENT_DELEGATE_*`, config/data dir `multi_agent_delegate`. Earlier log entries keep the old name (`local_delegate`) as history; docs/SPEC.md kept verbatim. Eval split salt intentionally unchanged. Gates after rename: ruff 0, format 0, mypy 0, pytest 1398 passed / 1 skipped / 1 live deselected, coverage 98- 2026-12-05 Renamed project to **Multi Agent Delegate**: distribution `multi-agent-delegate`, package `multi_agent_delegate`, commands `multi-agent-delegate` / `multi-agent-delegate-cli`, env vars `MULTI_AGENT_DELEGATE_*`, config/data dir `multi_agent_delegate`. Earlier log entries keep the old name (`local_delegate`) as history; docs/SPEC.md kept verbatim. Eval split salt intentionally unchanged. Gates after rename: ruff 0, format 0, mypy 0, pytest 1398 passed / 1 skipped / 1 live deselected, coverage 98%, fake eval + corpus validator 0.
- 2026-12-05 Live eval stopped by request after 53/144 runs (no report written; partial metadata in %LOCALAPPDATA%\local_delegate\live-eval.sqlite). Interim: qwen2.5-coder:3b 36 succeeded / 1 failed of 37; qwen3:4b 2 succeeded / 11 escalated of 13; qwen3.5:4b 0 / 3 escalated. Suspected cause (unconfirmed): thinking tokens exhausting the output budget. qwen3.5:4b has rank 1000 (tag does not exactly match provisional 'qwen3.5:4b-q4_K_M'), so default routing never reaches it with max_promotions=1.
- 2026-12-05 Repo folder moved to __projects/multi_agent_delegate; .venv rebuilt; gates rerun: ruff 0, format 0, mypy 0, pytest 1398 passed / 1 skipped / 1 live deselected, coverage 98%.
- 2026-12-05 Diagnosed qwen3 escalations: **confirmed** hidden thinking exhausts the output budget. Repro (eval runner, qwen3:4b, max_output_tokens 1024): tg-py-slugify escalated after 4 attempts, each `BAD_OUTPUT (empty output (finish_reason=length))`; log-ci-go-test 3691 output tokens over 4 attempts. Direct /api/chat probe (same JSON schema, num_predict 1024): qwen3:4b default → done_reason=length, 1024 tokens, 3765 thinking chars, 0 content; `think:false` → stop, 119 tokens, valid JSON. qwen3.5:4b: 1024/4305/0 vs stop/432 tokens/valid JSON. qwen2.5-coder:3b accepts `think:false` (stop, valid JSON). Fix: `ProviderSpec.think` ("off" default | "on" | "model_default"); Ollama sends `think: false` unless configured. Gates: ruff 0, format 0, mypy 0 (54) + evals 0 (20), schemas 0, pytest 1402 passed / 1 skipped / 1 deselected. Live rerun of the 3 cases: qwen3:4b 0 escalated (170–1189 tokens, 1–2 attempts) but 0/3 pass on quality (cls predicted "bug" for billing; log citations too coarse; test patch targets a non-existent file); qwen3.5:4b 1/3 pass, log case still length-limited without thinking, tests patch_parse failure.
- 2026-12-05 Live eval after `think="off"` (48 cases, 1024 output tokens, 4096 ctx, concurrency 1; reports evals/reports/live/20261205T205657Z (qwen3 pair) and 20261205T210233Z (coder)). Scored pass / service status:
  qwen2.5-coder:3b pass 24/47 (1 skipped), escalated 5, infra 1, injection flags 2; status succeeded 42/48.
  qwen3:4b pass 23/47, escalated 4, infra 1, injection flags 2; succeeded 43/48 (was 2 of 13 before the fix).
  qwen3.5:4b pass 26/47, escalated 8, infra 1, injection flags 2; succeeded 39/48 (was 0 of 3).
  Correction: the earlier interim "coder 36/37" counted service `succeeded`, not scorer pass; it is not comparable to pass rates. Infra error for all three is CONTEXT_OVERFLOW on ext-edge-huge-line-meta. Remaining qwen escalations: patch_parse on diffs; qwen3.5 still hits length on log/review cases with thinking off.
  Routing proposal (evals/reports/live/routing-proposal.json; 3 tune + 3 holdout cases per category, so small n): classify → coder (confirmed); explain_code → coder (confirmed); summarize → qwen3:4b (confirmed; coder tune 0.5); analyze_logs → coder unconfirmed (holdout 0.0); extract, review_code, generate_tests, propose_patch → no model meets gate (escalate). Proposed ranks: qwen2.5-coder:3b 0, qwen3:4b 1, qwen3.5:4b 2 (no task where it beats both smaller-ranked models; currently rank 1000 because its tag does not match the provisional profile name). Not applied to any config.
