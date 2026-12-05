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
