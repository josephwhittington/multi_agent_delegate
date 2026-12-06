# Multi Agent Delegate (`multi-agent-delegate`)

An MCP server that lets Claude Code (or any MCP client) hand **bounded, verifiable** engineering
tasks to models running on your own GPU through Ollama or an OpenAI-compatible local server:
summaries, log triage, code review, test and patch *proposals*, structured extraction.

It is built for "verified completion per dollar and per second", not raw speed. Every result is
parsed, schema-checked, evidence-checked against the files actually read, and either returned,
repaired once, retried on a larger local model, or handed back to Claude as `needs_escalation`
with a reason. It never silently succeeds on output that failed validation, and it never calls a
cloud model on its own.

> **Privacy note.** Inference is local, but the *results* (summaries, findings, diffs) are returned
> to your MCP client and therefore enter Claude's context. Files matching secret patterns (`.env`,
> keys, credentials, …) are never read.

## Status

Windows 11 + RTX 3070 Ti (8 GB) is the tested target. See [PROGRESS.md](PROGRESS.md) for the
per-requirement evidence, gate status and measured benchmark results, and
[docs/LIMITATIONS.md](docs/LIMITATIONS.md) before relying on it.

**Cloud worker (opt-in): Antigravity CLI (`agy`).** Claude can also delegate answer and read-only jobs
to AGY on the owner's Google AI Pro subscription. This needs four separate opt-ins: the provider, the
config's `allow_remote`, the workspace's `allow_remote`, and the request's `allow_remote`. Paid AI credits
are never used, and there is no silent fallback between local and cloud. Setup, the verified CLI
behaviour, the Claude orchestration rule and known limitations are in [docs/agy.md](docs/agy.md).

## Install (Windows)

1. Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), then pull at least
   one model, e.g. `ollama pull qwen2.5-coder:3b` and `ollama pull qwen3:4b`.
2. Clone this repo, then in it:
   ```powershell
   uv sync --locked
   uv run multi-agent-delegate-cli config init      # writes %APPDATA%\multi_agent_delegate\config.toml
   ```
3. Edit the config: add at least one workspace (the folders the server may read) and set
   `default_workspace`. Workspaces are untrusted by default (no commands ever run in them).
   ```toml
   default_workspace = "myproj"

   [[workspaces]]
   id = "myproj"
   root = 'C:\Users\me\code\myproj'

   [[providers]]
   id = "ollama"
   kind = "ollama"
   base_url = "http://127.0.0.1:11434"
   server_parallel = 4          # must match OLLAMA_NUM_PARALLEL
   # think = "off"              # default; thinking models otherwise burn the output budget

   [scheduler]
   global_slots = 2             # spec default; raise only after benchmarking
   ```
4. Check it: `uv run multi-agent-delegate-cli doctor`
5. Register it with Claude Code (prints the exact, correctly quoted command for your shell):
   ```powershell
   uv run multi-agent-delegate-cli install-snippet --shell powershell
   ```
   which looks like
   `claude mcp add --scope user multi-agent-delegate -- uv run --directory "C:\path\to\multi_agent_delegate" multi-agent-delegate`

## Tools

| Tool | What it does |
|---|---|
| `summarize_files(paths, objective)` | Source-grounded summary with line-range evidence |
| `review_code(paths, focus)` | Findings with severity, location, evidence, uncertainty |
| `analyze_logs(paths, objective)` | Clustered failures with evidence; secrets redacted |
| `extract_data(paths, schema)` | JSON constrained to a (strict subset of) JSON Schema |
| `generate_tests(paths, requirements)` | Test proposal as a diff, never written to disk |
| `propose_patch(paths, instruction)` | Unified diff with base hashes; optionally validated in a temp copy |
| `delegate_task(request)` / `delegate_batch(tasks)` | Generic task / DAG of tasks |
| `list_models`, `get_usage_stats`, `job_status`, `cancel_job` | Introspection and control |
| `submit_task(request)` | Start a task in the background; poll `job_status` (returns the result when done) |
| `get_artifact(artifact_id, offset)` | Page through a full output too large for one response |
| `check_patch_set(job_ids, workspace_id)` | Check finished patch jobs together before integrating: drop overlapping proposals, re-run the static patch checks against the current files (read-only) |
| `list_providers`, `provider_health` | Workers, remote/billing policy, CLI version, quota per window |
| `get_token_savings(scope, session_id, worker_kind, ...)` | Measured worker tokens (local vs AGY), Claude overhead, *estimated* net savings |

The convenience tools take optional `allow_remote`, `provider` and `session_id` parameters.
`delegate_task` and `submit_task` accept `idempotency_key`: a repeated key returns the stored result
and does not run the task again.

Responses are bounded (default ~2,000 tokens). Structured payloads are never cut mid-way: if one
does not fit it is omitted with an explicit warning.

## Configuration highlights

- **Workspaces**: explicit roots only. Traversal, symlinks/junctions (unless `follow_symlinks`),
  UNC/device paths, ADS and reserved names are rejected before anything is read.
- **Validation profiles**: configured commands (argv, no shell) that may run *only* in workspaces
  marked `trusted = true`, against a temporary copy with the patch applied. This executes
  repository code with your user rights; a temp copy is **not** a sandbox.
- **Remote endpoints / AGY**: need `remote = true` on the provider, `allow_remote = true` in the
  config, `allow_remote = true` on the workspace **and** `allow_remote` on the request. There is no
  automatic cloud fallback, and promotion never crosses between local and remote providers.
  Remote-bound requests never stage agent or tool config files (`remote_deny_patterns`).
- **Storage**: SQLite (WAL) under `%LOCALAPPDATA%\multi_agent_delegate`. Metadata and metrics only by
  default; result content is cached only with `storage.store_content = true`.

## Development

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                      # offline; uses fakes, no GPU
uv run pytest -m live              # one real Ollama call (needs qwen3:4b)
uv run python -m evals.runners.run --split all            # fake eval run
uv run python -m evals.runners.bench --fake               # fake benchmark
```

Architecture and module ownership: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Spec:
[docs/SPEC.md](docs/SPEC.md). Threat model: [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).
Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).
