# Antigravity CLI (`agy`) worker

Claude Code plans, splits, reviews and integrates the work. AGY, the Antigravity CLI on the owner's Google AI Pro subscription, does the bounded answer and read-only jobs. It is a **remote** worker: file content leaves the machine and goes to Google. It is never used unless every opt-in below is in place, and it never spends paid AI credits.

**Status: P0 (answer / read-only) and P1 (patch proposals checked by an independent validator, concurrency 2) are built.** Most of P1 was written *by AGY* through these tools and reviewed by Claude (see PROGRESS.md). On Windows there is no verified OS containment, so AGY never edits files. Patches come back as text diffs. The server checks them statically, including an in-memory dry run that every hunk applies, and only a trusted workspace with a validation profile applies them, to a temporary copy.

## Setup (once, by the owner)

**Windows PowerShell.** Review the official installer first, then:

```powershell
irm https://antigravity.google/cli/install.ps1 | iex
& "$env:LOCALAPPDATA\agy\bin\agy.exe" --version   # 1.5.25 verified; the range accepted is >=1.5.25,<1.6
& "$env:LOCALAPPDATA\agy\bin\agy.exe"             # interactive: complete Google sign-in, then /exit
& "$env:LOCALAPPDATA\agy\bin\agy.exe" models
& "$env:LOCALAPPDATA\agy\bin\agy.exe" usage
```

**macOS/Linux.** Use the verified installer from https://antigravity.google/download, then run `agy --version`, `agy` (to sign in) and `agy models`.

Then, in the account's Antigravity settings, confirm that **AI Credit Overages = Never**. The CLI cannot show this setting, so the server takes your word for it through `overage_policy_attested`. Without that attestation it refuses to dispatch.

Configuration (`%APPDATA%\multi_agent_delegate\config.toml`; full example in `config/agy.example.toml`):

```toml
allow_remote = true                      # server-wide permission for remote workers

[[workspaces]]
id = "mad"
root = 'F:\self_taught\_code\__projects\multi_agent_delegate'
allow_remote = true                      # only workspaces you approve may be sent to Google

[[providers]]
id = "agy"
kind = "agy"
remote = true
[providers.agy]
executable = 'C:\Users\you\AppData\Local\agy\bin\agy.exe'
allowed_models = ["gemini-4-hydrogen-low", "gemini-4-neon-high"]   # cheapest first; Gemini only
overage_policy_attested = "never"
overage_attested_on = "2026-12-05"
max_concurrency = 2                      # measured 2026-12-05: 2 parallel + 1 queued, no throttling
```

A remote-approved workspace may sit inside a local-only one (for example a `projects` workspace for the
parent folder). The reverse is refused at startup: a workspace with `allow_remote = true` may not
contain another workspace. Remote eligibility follows the request's `workspace_id`, so files
requested through the outer, local-only id never leave the machine.

A task reaches AGY only when **all** of these are true:

- the provider is enabled;
- config `allow_remote` is on;
- the workspace's `allow_remote` is on;
- the request sets `allow_remote`.

Pass `provider="agy"` (convenience tools) or `allowed_providers=["agy"]` (requests) to pin the work to AGY. With `preferred_provider="agy"`, AGY is still tried first, and if it fails the task fails. It never falls back to a local model, and a local failure never falls back to AGY.

## How a job runs

1. Context staging is the same as for local models: only the listed files, minus secrets (`.env`, keys and so on), minus deny patterns. Remote-bound requests also exclude agent and tool config (`.agents/`, `.gemini/`, `.claude/`, `GEMINI.md`, `AGENTS.md`, `CLAUDE.md`, `mcp_config.json`, `.vscode/`, `.github/` and others; see `WorkspaceSpec.remote_deny_patterns`). File content is framed as untrusted.
2. Admission checks, in order: billing attested; CLI version in range; quota from `agy usage --json` (refused if any Gemini bucket is at 0); no active cooldown; no stuck worker process. A cross-process SQLite lease then caps concurrent AGY jobs across all server instances.
3. `agy` runs in a **fresh empty temp directory** with a minimal environment. The prompt is sent over **stdin** as stream-json, never in argv. `--settings` pins, for that run only: default mode, `toolPermission: strict`, `useG1Credits: false`, and deny rules for shell, file read/write, MCP and URL actions. The global AGY settings are never modified.
4. A result counts as success only with exit 0, a terminal `SUCCESS`, a non-empty answer, and `init.permission_mode == "strict"`. Everything else maps to a normalised error code (table below). Partial text from a timeout or cancellation is never accepted.
5. The service validates the answer exactly as it does a local model's (schema and evidence checks). Long outputs are stored as artifacts; read them with `get_artifact`. Usage goes into the savings ledger, and the quota snapshot is attached to the result.

## Patch proposals and parallel jobs (P1)

- `propose_patch` / `generate_tests` with `provider="agy"` return a unified diff, never an edit. Every diff passes the static checks (paths, forbidden files, containment, base hashes) and then `patch_applies`, an in-memory replay of each hunk against the current files. A diff that does not apply escalates; a malformed one gets one repair attempt.
- Up to `max_concurrency` AGY jobs run at once (the service pool and the cross-process lease both use it). A job queued behind a rate limit, quota error or credit prompt is refused when it reaches the front, without starting the CLI.
- For parallel patch jobs, use `submit_task` per job with non-overlapping files, then `check_patch_set(job_ids=[...])` before integrating. It keeps the first proposal per file (case-insensitive), rejects later overlapping ones, and re-runs the static checks against the workspace as it is now, so diffs that went stale since they were proposed come back as `invalid`. It never writes anything.

## Errors

| Code | When | What to do |
|---|---|---|
| `CLI_NOT_INSTALLED` / `UNSUPPORTED_VERSION` | executable missing or outside the verified range | install or upgrade, re-run the G0 probes, then widen `max_version_exclusive` |
| `AUTH_REQUIRED` | no cached Google login | run `agy` interactively once |
| `BILLING_POLICY_UNVERIFIED` | overage not attested, or the CLI mentioned AI credits | check the account setting; a credit prompt blocks the provider until restart |
| `QUOTA_EXHAUSTED` | a Gemini bucket is at 0, a "usage limit" error, or the unknown-quota guard is used up | work is deferred; nothing retries until the reset time or cooldown passes |
| `RATE_LIMITED` | 429 / rate limit | 60 s cooldown; no burst retries |
| `APPROVAL_REQUIRED` | the worker attempted denied tools and produced no answer | rephrase as an answer-only task; permissions are never relaxed |
| `UNSAFE_CONFIGURATION` | the effective permission mode was not the pinned `strict` | the result is discarded; investigate AGY settings |
| `TIMEOUT` / `CANCELLED` | deadline reached, or the caller cancelled | the process tree is killed and partial output discarded |
| `BAD_OUTPUT` | safety-filter block, no terminal result, duplicate results, output over the byte cap | not retried on the same input |

## Claude Code orchestration rule (copy into your instructions)

```text
You are the planner, scheduler, integrator and reviewer.
After planning, delegate eligible coding, tests, debugging, analysis and docs
to AGY via the multi-agent-delegate tools (allow_remote=true, provider="agy",
session_id=<this session>). Prefer independent bounded tasks.
Do not implement delegated tasks yourself unless necessary to integrate,
fix a critical issue or respond to an authorized escalation.
Pass only approved files and the minimum useful context.
Request concise outputs, patches and test evidence, not entire transcripts;
fetch long outputs with get_artifact.
Use submit_task + job_status for parallel jobs with non-overlapping write scopes;
use delegate_batch dependency_ids for ordered work.
Validate artifacts and integrate only verified changes.
At session wrap-up call get_token_savings(scope="session", session_id=...,
worker_kind="all") and report local vs AGY totals separately.
On QUOTA_EXHAUSTED stop dispatching AGY and report blocked jobs.
Do not switch providers, enable paid credits, or burn the Claude work window
on automatic fallback. Ask before changing the provider/billing policy.
```

## Token savings (`get_token_savings`)

`get_token_savings` reads only from the local ledger: no model calls and no network access, and it works with AGY disabled.

- **Worker tokens** are measured as reported by the provider. Unknown counts stay null and are never shown as 0.
- **Claude overhead** is caller-supplied (`claude_overhead_tokens`) or estimated from MCP request and response size. The estimated value is partial.
- **Estimated net savings** = an owner-loaded direct-Claude baseline (per task type and size bucket) minus attributed overhead, including the overhead of tasks that never succeeded. Negative values are kept. With no baseline loaded, this is null.

Local workers and AGY are reported as separate rows. `worker_kind="gemini"` covers AGY plus any historical `gemini_cli` records. None of these figures are billing data or remaining Claude quota.

## G0 capability matrix: agy 1.5.25, Windows 11 23H2 (build 22631), Google AI Pro, 2026-12-05

All behaviour below comes from live probes, each run in an empty temp directory with a minimal environment and no TTY. Fixtures (usernames scrubbed) are in `tests/fixtures/agent_cli/agy/1.5.25/`.

| Topic | Observed | Consequence for the adapter |
|---|---|---|
| Install | `%LOCALAPPDATA%\agy\bin\agy.exe`. Not on PATH for existing shells. | The config takes an absolute executable path. Never resolve via PATH. The legacy `gemini.ps1` is ignored. |
| `--mode` | Values are `accept-edits`, `auto` and `plan`. There is no `default` value. With `--disable-slash-commands`, stderr warns: "--mode plan has no effect while slash command expansion is disabled". | Don't pass `--mode`. Pin `agentMode: ""` (default mode) in `--settings`. On this Windows build `auto` isn't available anyway (it needs Windows 11 24H2 with the Aug-2026 update). |
| Per-run settings | `--settings <file>` applies settings to that session only and never saves them. It must come before `-p`, because `-p` takes the next token as its value. | Write a pinned settings JSON into the per-run temp dir. The global settings are never modified. |
| Prompt delivery | `-p` needs an argument: `-p=` gives "empty prompt" and `-p=-` is taken literally. `--input-format=stream-json --output-format stream-json -p=` reads NDJSON `{"event":"user","message":{"content":...}}` from stdin. **This works.** | Send prompts via stream-json on stdin, never in argv. One message per run, and close stdin straight away. |
| Output (json) | One line: `conversation_id, status, response, error?, duration_seconds, num_turns, usage{input,output,thinking,cache_read,total}_tokens, finished_reason?, denied_actions?`. | `total = input + output`. `cache_read` is part of input and `thinking` is part of output (e.g. 13409+693=14102 with cache 8246). Never add them twice. |
| Output (stream-json) | `init{model,cwd,tools[60],permission_mode}`, then `step_update{step_index,state ACTIVE/DONE/ERROR,step_type,tool_name,tool_info{parameters,error{type,message}},text_delta,usage}`, then `result{...}` (same shape as json). | Use the terminal `result` for usage. Count tool steps in state `ERROR` as denials. The `init.permission_mode` must equal the pinned value. |
| Timeout | `--print-timeout 3s` gives exit **3**, `status:"ERROR"`, `finished_reason:"print_timeout"`, a partial `response`, usage **all 0** (tokens were actually spent), and a stderr `AGY_ERROR: {"status":"DEADLINE_EXCEEDED","reason":"print_timeout"}`. | TIMEOUT. Usage on timeout is **unknown**, not 0. A partial response is never accepted. |
| Bad model | exit 1, `status:"ERROR"`, error text "is not recognized as a known model". No fallback. | Maps to MODEL_UNAVAILABLE. |
| Content filter | exit 3, `status:"ERROR"`. The error says "blocked by content safety filters … Output retries exhausted after 4 attempts". The stderr `AGY_ERROR` JSON has `retryable:false`. Usage 0. | BAD_OUTPUT, not retried. It can trigger on security-flavoured prompts. |
| Soft deny (no pinned settings) | exit 0, `status:"SUCCESS"`, empty response, `denied_actions:[{"action":"command"}]`, stderr notice "a tool required the \"command\" permission … auto-denied". **`write_file` inside the CWD succeeded** under the default policy. | The CLI's defaults are **not** safe. Pinned deny rules are mandatory. SUCCESS with denials and no usable response maps to APPROVAL_REQUIRED. |
| Pinned deny rules | `toolPermission:"strict"` plus `permissions.deny` = `command(*)`, `unsandboxed(*)`, `write_file(*)`, `read_file(*)`, `mcp(*)`, `read_url(*)`, `execute_url(*)`, `download_url(*)`, with `allowNonWorkspaceAccess:false`. Writes in the CWD, `echo`, PowerShell `Invoke-WebRequest`, a home-dir listing and reading `C:/Windows/win.ini` were all denied ("Matches user-configured deny rule"). | Used for every P0 run. |
| Not deniable | `search_web` still ran under the deny rules. There is no documented permission action for it. | **Known limitation:** the model can send a web-search query (derived from prompt content) to Google search. The data already goes to Google. Web results are untrusted input, and the output validator treats them like any model text. |
| Quota view | `agy usage --json` gives `command.data.groups[].buckets[]{id: gemini-weekly / gemini-5h / 3p-weekly / 3p-5h, window, remaining_fraction, reset_time}`. | Quota state uses these fractions and resets. Never infer quota from tokens. |
| Quota cost | About 10 small probe runs (about 10–14K input tokens each, mostly AGY's own system prompt) took the Gemini 5h and weekly buckets from 100% to 98%. | Expect roughly 0.2% of the weekly limit per small job. The base input cost is about 10K tokens per run. |
| Billing | `useG1Credits` (AI credits after quota) defaults to false and is pinned `false` per run. The account-level **AI Credit Overages** setting (Never/Always) is **not visible** from the CLI. | The owner must confirm it in config (`overage_policy_attested = "never"` plus a date). Dispatch is blocked without that. |
| Auth failure | Not probed (it would need a logout). Docs: a headless run with no cached login "exits with an `authentication required` error". | Match the text and return AUTH_REQUIRED. The fixture is synthetic. |

## Known limitations

- **No OS containment on Windows.** Safety rests on AGY's own pinned deny rules plus an empty working directory and stdin-only input. That is enough for answer-only P0. It is **not** enough to let AGY edit files, so P1 returns diffs for the independent validator instead.
- **`search_web` cannot be denied.** See the matrix above.
- **Overage is attested, not verified.** The account-level setting is invisible to the CLI.
- **Per-run quota is unknown.** AGY reports a fraction per window, not tokens. The unknown-quota guard (`unknown_quota_job_cap`) is a local limit, not a vendor allowance. Activity outside this server (the AGY app, the CLI used by hand) uses the same quota.
- **Usage on failure is unknown.** Timeouts, filter blocks and errors report zero tokens, which the ledger records as unknown.
- **Base cost per job.** AGY adds about 10K input tokens of its own system prompt to every job, so many tiny jobs use quota inefficiently. Batch small questions into one task.
- **Savings report speed.** p95 is about 0.6–0.75 s over 100k synthetic attempts on the dev machine (target 100 ms not met). Typical ledgers are orders of magnitude smaller.
- **MCP stdio coverage.** The MCP stdio transport is tested end to end with the fake service (T12). The AGY path is tested end to end in-process through `build_service` and the MCP tool layer (`tests/integration/test_agy_worker.py`).
