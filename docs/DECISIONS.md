# Decision log

| # | Date | Decision | Why |
|---|---|---|---|
| 1 | 2026-12-05 | Contracts frozen first (`contracts-v1`), eight streams built in parallel git worktrees against deterministic fakes; integrator merges with path-ownership checks | Spec §9; avoids divergent schemas and blocking on a GPU |
| 2 | 2026-12-05 | All dependencies locked in W0; workers may not touch `uv.lock` | Prevents lock-file conflicts between parallel workers |
| 3 | 2026-12-05 | Shared `AppConfig`, `OutputParser` protocol and fixed `build_service` entry added to contracts before any worker started | Three streams would otherwise have invented incompatible versions |
| 4 | 2026-12-05 | `.gitattributes` forces LF | Worktree checkouts with CRLF broke the schema snapshot test |
| 5 | 2026-12-05 | contracts v1.1: config loader moved into `contracts`; `OmittedItem.reason` gains `duplicate` | cli and mcp_server may not import each other (removed a byte-identical copy); aliases were mislabelled `ignored` |
| 6 | 2026-12-05 | Deferred proposals: `ModelProfile.source`, `InferenceRequest.deadline_ms`, thinking-token usage, `Validator.version`, pool fixed VRAM in estimates, `WorkerCallback` job context, `Provider.unload`, loaded-model sizes in health, permit occupancy metric, request temperature | Each is handled locally today without loss of correctness; revisit if a second implementation needs them |
| 7 | 2026-12-05 | Output budget floor of 512 tokens; `finish_reason=length` with empty/unparseable text is BAD_OUTPUT (repairable) | Live finding: qwen3 spent 141 output tokens of hidden reasoning on a one-word answer |
| 8 | 2026-12-05 | Routing: configured/provisional rank first; among equal rank, smaller known weights first; names never used for capability | Integration found unknown models tied at rank 1000 were ordered alphabetically, which could try a larger model first |
| 9 | 2026-12-05 | `allow_patch` is accepted but unused; V1 never applies patches (proposals + temp-copy validation only) | Spec: patch application deferred until safety gates pass |
| 10 | 2026-12-05 | Result content cache off by default (metadata only) | Spec §8: content storage opt-in; also keeps code out of SQLite |
| 11 | 2026-12-05 | Global slots default 2 even though `OLLAMA_NUM_PARALLEL=4` on the target machine | Spec §5: start at two, raise only on benchmark evidence |
| 12 | 2026-12-05 | `mcp` 2.3.0 `MCPServer` (formerly FastMCP) | Locked SDK renamed the class; `mcp.server.fastmcp` now raises on import |
| 13 | 2026-12-05 | Ollama `think: false` by default (`ProviderSpec.think`, tri-state string because TOML has no null) | Measured: qwen3:4b/qwen3.5:4b spent all 1024 output tokens on hidden reasoning and returned empty content; with thinking off both returned valid JSON in 119/432 tokens. Larger budgets were rejected as the default: the reasoning costs ~7–9 s per 1024 tokens and still may not finish |
| 14 | 2026-12-05 | AGY is a `Provider` kind (answer-only P0) behind the existing pipeline, not a separate agent stack | Reuses context filtering, parser, validator, routing and telemetry unchanged; the AGY-specific parts (process, quota, billing) sit behind `generate()` |
| 15 | 2026-12-05 | AGY prompt over stdin (stream-json), pinned `--settings`, no `--mode` | G0: `--mode default` does not exist; `--settings` is per-run and never saved; `-p` needs an argument and stdin stream-json works |
| 16 | 2026-12-05 | Gemini models only; Claude-via-AGY slugs rejected by config | Owner decision: keep the Claude pool for Claude Code; Gemini quota is separate |
| 17 | 2026-12-05 | Workspace-level `allow_remote` added as a fourth opt-in | Spec §7 "approved path/data scope"; the existing workspace covers all of __projects |
| 18 | 2026-12-05 | No promotion across local and remote providers | Spec: no silent provider fallback; AGY failure must not silently become a local answer or vice versa |
| 19 | 2026-12-05 | Savings ledger aggregated in SQL per logical task; per-run semantics kept although p95 misses 100 ms at 100k rows | Correctness (half-open ranges, logical-task dedupe) over speed; incremental rollup is the known path if ever needed |
| 20 | 2026-12-05 | `tzdata` runtime dependency | `zoneinfo` has no system database on Windows; reports use America/New_York calendar buckets |
