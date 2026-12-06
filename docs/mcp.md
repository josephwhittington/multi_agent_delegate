# MCP transport and CLI (W6)

## Install in Claude Code

Print the exact command for your shell (paths with spaces and apostrophes are quoted correctly):

```
uv run multi-agent-delegate-cli install-snippet            # detects the shell
uv run multi-agent-delegate-cli install-snippet --shell all
```

Example output for `C:\Users\Jane Doe\My Projects\multi_agent_delegate`:

| Shell | Command |
|---|---|
| PowerShell | `claude mcp add --scope user multi-agent-delegate '--' uv run --directory 'C:\Users\Jane Doe\My Projects\multi_agent_delegate' multi-agent-delegate` |
| cmd.exe | `claude mcp add --scope user multi-agent-delegate -- uv run --directory "C:\Users\Jane Doe\My Projects\multi_agent_delegate" multi-agent-delegate` |
| bash | `claude mcp add --scope user multi-agent-delegate -- uv run --directory 'C:\Users\Jane Doe\My Projects\multi_agent_delegate' multi-agent-delegate` |

Quoting rules:
- PowerShell: single quotes, embedded `'` (and typographic single quotes) doubled. The `--` is quoted
  because PowerShell drops a bare `--` when `claude` is an npm `.ps1` shim.
- cmd.exe: double quotes. Paths containing `"`, `%` or `!` are refused (cmd cannot quote them safely);
  use PowerShell or bash for those.
- bash: single quotes, embedded `'` written as `'\''`.

PowerShell and cmd quoting are verified by tests that run the generated line in real `powershell.exe` and
`cmd.exe` (`tests/unit/cli/test_snippet.py`).

## Configuration

Source order: `--config PATH` > env `MULTI_AGENT_DELEGATE_CONFIG` > `%APPDATA%\multi_agent_delegate\config.toml`
(POSIX: `~/.config/multi_agent_delegate/config.toml`, honouring `XDG_CONFIG_HOME`) > built-in defaults.
The TOML mirrors `contracts.AppConfig`; unknown keys are rejected. A relative `storage.path` resolves
against the data dir `%LOCALAPPDATA%\multi_agent_delegate` (POSIX: `~/.local/share/multi_agent_delegate`).

TOML tip for Windows paths: `'C:\Users\me\proj'` (literal string) keeps backslashes; a path containing
an apostrophe needs a basic string with doubled backslashes: `"C:\\Users\\O'Brien\\proj"`.

Configuration errors are printed to stderr with the offending key (values are never echoed) and exit 2.

## CLI (`multi-agent-delegate-cli`)

| Command | Purpose | Exit codes |
|---|---|---|
| `doctor` | config source, data dir, workspaces, provider health, models | 0 ok, 1 no healthy provider/service error, 2 config error |
| `config init [PATH] [--force]` | write a commented example; never overwrites without `--force` | 0 / 1 |
| `config validate` | validate the active config | 0 / 2 |
| `config show` | JSON dump with credentials (URL userinfo, keys, tokens) redacted | 0 / 2 |
| `install-snippet [--shell powershell\|cmd\|bash\|all] [--directory DIR]` | registration command | 0 / 2 |
| `stats [--since EPOCH] [--task-type T]` | metrics JSON (token savings are estimates) | 0 / 1 / 2 |

`--config` and `--fake` (or `MULTI_AGENT_DELEGATE_FAKE_SERVICE=1`) work before or after the subcommand.

## Server (`multi-agent-delegate`)

`multi-agent-delegate [--config PATH] [--fake] [--log-level LEVEL]` serves MCP over stdio. Built on the MCP
Python SDK 2.x (`mcp.server.mcpserver.MCPServer`, the renamed `FastMCP`).

Tools: `delegate_task(request)`, `delegate_batch(tasks, fail_fast=false)`, `summarize_files`,
`review_code`, `generate_tests`, `propose_patch`, `analyze_logs`, `extract_data` (all
`(paths, <objective|focus|requirements|instruction|schema>, workspace_id?)`), `list_models()`,
`get_usage_stats(since?, task_type?)`, `job_status(job_id)`, `cancel_job(job_id)`.

- `delegate_task` accepts a `TaskRequest`; `task_id` defaults to a fresh uuid4 hex, `workspace_id` to
  `default_workspace`, limits to `[limits]`. `allow_remote` / `allow_patch` are refused (ACCESS_DENIED)
  unless enabled in the config.
- Convenience tools always use fresh task ids, `allow_patch=false`, `allow_remote=false`. Patch tools never
  write files.
- No `workspace_id` and no `default_workspace` → `INVALID_INPUT`. Unknown workspace → `INVALID_INPUT`.
- Every tool description states: results come from a local model, are unverified beyond the listed
  validation, and the response enters Claude's context.
- The transport adds a deadline guard of `timeout_ms + 5 s` (TIMEOUT on expiry).

### Orchestrator guide (Claude Code delegating implementation work)

Lessons from real sessions, so the next orchestrator gets it right first time:

- **Patches are diffs, not applies.** `task_type="propose_patch"` returns a unified diff (in the result
  or an artifact). Keep `allow_patch=false`: `true` asks the server to apply the patch and is refused with
  ACCESS_DENIED unless `allow_patch_apply` is configured (V1 never applies). The orchestrator applies the
  diff with `git apply`, reviews it and runs the tests.
- **Routing to AGY needs all three:** `allow_remote=true`, `allowed_providers=["agy"]` (pins the provider,
  so routing never falls back to a local model), and a `workspace_id` whose workspace sets `allow_remote`.
  `model_hint` picks the Gemini model (e.g. `gemini-4-hydrogen-low` or `-medium`). Set a large
  `context_tokens` (e.g. 200000), `max_output_tokens` up to 32768 and `timeout_ms` around 1800000.
- **The worker sees only `relative_paths`, and they must be files** (a directory is rejected with INVALID_INPUT). It cannot browse the repo. List every file it must read,
  including reference implementations and saved CLI help text. Put the frozen interface it must
  implement (exact signatures) in the prompt, so parallel jobs need not read each other's files.
- **Parallel work:** `submit_task` once per work package returns a `job_id` immediately. The AGY pool runs
  `max_concurrency` jobs at a time and queues the rest. Give each job disjoint write paths. Jobs that need
  another job's code must wait until that diff is applied, because workers read the live working tree.
- **Waiting cheaply:** don't poll `job_status` in a loop (every response costs orchestrator tokens). Run `scripts/wait_jobs.py <job_id>...` in the background; it
  watches the `jobs` table in
  `%LOCALAPPDATA%\multi_agent_delegate\multi_agent_delegate.sqlite` (`job_id`, `status`, `model_id`,
  `attempts`, `error_code`, `result_json`) and exits when a job reaches a terminal state. Then run
  `scripts/job_result.py <job_id> <out.diff>` for a compact summary and the saved diff, instead of calling
  `job_status` once.
- **Never reconnect `/mcp` or restart the server while jobs run.** In-flight jobs die. The server also
  loads these instructions and code changes only at start.
- **Check diffs before rejecting them.** AGY sometimes writes wrong hunk-header counts or leaves out the
  final newline. Fix those by hand instead of spending another attempt. Also check the MCP tool arguments
  that tests use against `server.py`, because workers invent them.
- **Usage:** pass `orchestrator_session_id` on every task, and call
  `get_token_savings(session_id=..., worker_kind="all")` at wrap-up.

### Responses

One text block of JSON, bounded by `limits.max_return_tokens` (estimate `ceil(chars/3)`):
1. free text (summaries, explanations, descriptions, validation details) is shortened first, each cut
   listed in `warnings` with original and kept length;
2. structured payloads (`extract.data`, patch `diff`/`expected_hashes`, review `findings`, log `clusters`,
   `code`, evidence, validation, artifacts) are never cut: they are removed whole, largest first, with a
   warning and an `omitted` entry `{field, chars, reference: {job_id, artifacts}}`;
3. then run metadata (usage, timing, ...) is dropped with a warning;
4. last resort: status, ids and error only.

Errors: `{"status": "failed"|"cancelled", "error": {"code", "retryable", "safe_message"}}` with
`isError: true`. Unexpected exceptions become `PROVIDER_ERROR` with a generic message; tracebacks go to
stderr only.

### Transport hygiene

Logging is configured to stderr before anything else. During startup (config load, service
construction) `sys.stdout` is redirected to stderr; while serving, the SDK diverts fd 1 to stderr for
anything that is not a frame. Shutdown always calls `service.aclose()`. Tested by
`tests/integration/mcp_server/test_stdio_subprocess.py` (T12): a real subprocess, an SDK client, and a
raw-pipe test where a startup `print()` must land on stderr while every stdout line parses as JSON-RPC.
