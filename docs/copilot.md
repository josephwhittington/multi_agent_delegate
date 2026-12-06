# GitHub Copilot CLI (`copilot`) worker

GitHub Copilot CLI is a third worker (`kind = "copilot"`), opt-in and disabled by default (`enabled = false`). Like AGY, it is a **remote** worker: staged file content leaves the machine and goes to GitHub Copilot. It is never used unless every opt-in is enabled, and it never spends paid additional usage.

## Verified facts for CLI 1.0.121

All CLI facts below are grounded in the captured `copilot` 1.0.121 help files under `docs/copilot-cli-1.0.121/`. Anything not in those help files is marked **UNVERIFIED**.

- **Install location:** `%LOCALAPPDATA%\GitHubCopilotCLI\copilot.exe`, not on `PATH` — **UNVERIFIED** (not stated in the 1.0.121 help files).
- **Flags we use:**
  - `-p` / `--prompt <text>`: execute a prompt in non-interactive mode and exit after completion (`help.txt:226-228`).
  - `--output-format json`: JSONL output, one JSON object per line (`help.txt:215-217`).
  - `--model <model>`: set the AI model to use (`help.txt:188-190`).
  - `--max-ai-credits <credits>`: set max AI credits for the session (`help.txt:177-178`); minimum `30` AI credits, **soft cap** (usage is known only after a response returns, so one response can go past the limit before the next model call is blocked; `help-limits.txt:12,16-17`).
  - `--no-auto-update`: disable downloading CLI updates automatically and run the version bundled in the executable (`help.txt:198-201`, `help-environment.txt:11`).
  - `--usage-output-file <file>`: write final usage statistics as JSON, including `totalNanoAiu` (`10^9` nano AIU = 1 AI credit; `help.txt:270-275`, `help-billing.txt:48-51`).
  - `--available-tools`, `--excluded-tools`, `--deny-tool`: `--available-tools` / `--excluded-tools` control which tools the model can see, and `--deny-tool` blocks tool permissions (deny rules win over every allow; `help.txt:97-98,122-127,154-155`, `help-permissions.txt:32-34`).
  - `--disable-builtin-mcps`: disable all built-in MCP servers (`github-mcp-server`, `githubiq`; `help.txt:131-133`).
  - `--sync-session=off`: disable read-only account history sync for the run (`help.txt:262-265`).
- **Flags we never pass:**
  - `--allow-all`, `--allow-all-tools`, `--allow-all-paths`, `--allow-all-urls`, `--yolo`: enable all permissions (`help.txt:57-72,278-280`, `help-permissions.txt:87-88`).
  - `--share`, `--share-gist`: share session to a markdown file or secret GitHub gist (`help.txt:251-256`).
  - `--trust-folder`: trust the working directory's configuration for the session (`help.txt:266-269`, `help-permissions.txt:126-127`).
  - `--enable-all-github-mcp-tools`: enable all GitHub MCP server tools (`help.txt:145-148`).
  - `--additional-mcp-config`: load additional MCP server configuration (`help.txt:48-54`).

## Setup (Windows PowerShell, once by the owner)

Create a dedicated `COPILOT_HOME` worker profile directory (never your personal `~/.copilot`), sign in once interactively with your Copilot Pro account, then exit:

```powershell
$env:COPILOT_HOME = "$env:LOCALAPPDATA\multi_agent_delegate\copilot_profile"
New-Item -ItemType Directory -Force -Path $env:COPILOT_HOME | Out-Null
& "$env:LOCALAPPDATA\GitHubCopilotCLI\copilot.exe" --version
& "$env:LOCALAPPDATA\GitHubCopilotCLI\copilot.exe"   # sign in with Copilot Pro, then exit
```

Never export `GITHUB_TOKEN`, `GH_TOKEN`, or `COPILOT_GITHUB_TOKEN` for the worker. Those variables take precedence over stored credentials (`help-environment.txt:37`), and the worker strips them.

## Billing checklist

1. Open your GitHub Copilot billing settings (`github.com/settings/copilot`; `help-billing.txt:59-61`).
2. Confirm your **Copilot Pro** plan is active.
3. Confirm **additional paid usage is disabled** (a `$0` budget).
4. Only then set `overage_policy_attested = "never"` and `overage_attested_on = "YYYY-MM-DD"` in config.

A local `--max-ai-credits` cap is **not** overage protection: it is a soft cap checked after each response (`help-limits.txt:16-17`), and full account billing is on GitHub, not in the CLI (`help-billing.txt:60-61`).

## Configuration reference (`CopilotSpec`)

All fields in `CopilotSpec` (`src/multi_agent_delegate/contracts/config.py:145-173`):

| Field | Default | Meaning |
|---|---|---|
| `executable` | (required) | Absolute path to `copilot` / `copilot.exe` (never resolved via `PATH`). |
| `worker_profile` | (required) | Absolute path to dedicated `COPILOT_HOME` holding the worker's native login. |
| `allowed_models` | (required, min 1) | Model IDs the router may request, cheapest first; `auto` is refused. |
| `default_model` | `None` | Optional default model ID (must be in `allowed_models`). |
| `min_version` | `"1.0.121"` | Inclusive lower CLI version bound. |
| `max_version_exclusive` | `"1.1"` | Exclusive upper CLI version bound. |
| `max_task_seconds` | `600.0` | Per-job timeout in seconds (`0 < x <= 3600`). |
| `max_concurrency` | `1` | Maximum concurrent Copilot jobs (`1..4`). |
| `max_output_bytes` | `4194304` | Maximum output size in bytes (min `65536`). |
| `max_ai_credits_per_job` | `30.0` | Soft session cap passed as `--max-ai-credits` (min `30.0`). |
| `allow_paid_overage` | `False` | Fixed `False`; paid additional usage is never allowed. |
| `allow_provider_fallback` | `False` | Fixed `False`; never falls back to another provider. |
| `overage_policy_attested` | `"unverified"` | Must be `"never"` or dispatch is blocked with `BILLING_POLICY_UNVERIFIED`. |
| `overage_attested_on` | `None` | Date string (`YYYY-MM-DD`) when overage policy was attested. |
| `quota_unknown_policy` | `"conservative"` | Policy when quota is unknown: `"conservative"` or `"block"`. |
| `unknown_quota_job_cap` | `10` | Local job cap when quota cannot be observed (not a vendor allowance). |
| `quota_unknown_cooldown_seconds` | `900.0` | Cooldown in seconds when quota is unknown. |

## Capability matrix

| Feature | 1.0.121 status | How verified |
|---|---|---|
| Non-interactive prompt (`-p`) | Supported | `help.txt:226-228` |
| JSONL output (`--output-format json`) | Supported | `help.txt:215-217` |
| Usage JSON (`--usage-output-file`, `totalNanoAiu`) | Supported | `help.txt:270-275`, `help-billing.txt:48-51` |
| Soft AI credit cap (`--max-ai-credits`, min 30) | Supported (soft cap) | `help-limits.txt:12,16-17` |
| Tool filtering (`--available-tools`, `--excluded-tools`, `--deny-tool`) | Supported | `help.txt:97-98,122-127,154-155`, `help-permissions.txt:32-34` |
| Disable built-in MCPs (`--disable-builtin-mcps`) | Supported | `help.txt:131-133` |
| Disable session sync (`--sync-session=off`) | Supported | `help.txt:262-265` |
| Disable auto-update (`--no-auto-update`) | Supported | `help.txt:198-201` |
| Windows install path (`%LOCALAPPDATA%\GitHubCopilotCLI\copilot.exe`) | UNVERIFIED | Not in 1.0.121 help files |

## Security model

- **Three-level remote opt-in:** `allow_remote` must be enabled at the server (`AppConfig.allow_remote`), workspace (`WorkspaceSpec.allow_remote`), and request level, plus `remote = true` and `enabled = true` on the provider.
- **Staged files only:** only approved, filtered workspace files are staged; secrets and remote deny patterns are excluded.
- **Read-only tool allowlist:** the worker uses a read-only tool allowlist and denies write/shell/MCP/URL actions.
- **Patches are diffs, never applied by Copilot:** Copilot returns unified diffs validated by the server; Copilot never edits workspace files directly, and never commits or pushes.

## Limitations and live gates

- Live gates **T19** (read-only smoke), **T20** (patch smoke), and **T21** (1/2/4 concurrency benchmark) are **NOT YET RUN**.
- `--max-ai-credits` is a soft cap; one response can exceed it before the next call is blocked.
- Account-level billing and additional paid usage settings are on GitHub and cannot be verified by the CLI.

## Live verification: T19 (2026-12-05, PASSED)

Owner setup: dedicated worker profile `COPILOT_HOME=C:\Users\<you>\.copilot-worker`, signed in with the
Copilot Pro account; additional paid usage disabled on GitHub (owner-confirmed).

1. **Raw CLI call** with the provider's exact flags, `claude-haiku-5.5`, prompt "Return only the word
   READY.", in an empty temp folder: exit 0, answer `READY`, **0.32 AI credits** (`totalNanoAiu`
   321940000, 1 premium request). About 25.7k input tokens, almost all of it Copilot's own system
   prompt written to the prompt cache, and 4 output tokens. Nothing was written to the working folder.
   All 4 MCP servers, including the built-in GitHub one, reported `disabled`, and the model made no tool
   requests. The captured output is the regression fixture `tests/fixtures/copilot/live_t19_*`.
2. **Through the real MCP server** (`tests/integration/providers/test_live_copilot.py`, `-m live`):
   `review_code` on a synthetic workspace with a `.env` secret → succeeded in 1 attempt and found the
   divide-by-zero bug with grounded evidence; all 4 validation checks passed. Usage 26,657 in (18,123
   cached, provider-reported) / 696 out (425 reasoning), **0.16 AI credits**, recorded in the savings
   ledger under worker kind `copilot`. The workspace bytes were unchanged, and the secret was absent from
   the response and the server log.

What T19 settled:

- **Event format:** the terminal event is a top-level `result` with `exitCode`, `sessionId` and `usage`.
  The final text is in `assistant.message` `data.content`, and the model is in `data.model`.
- **Usage file:** token counts are under `modelMetrics[<model>].usage`. `inputTokens` already includes
  cache reads and writes. The parser was fixed for both.
- **Tools:** passing `--available-tools` with no value gave a run with no tool requests and no MCP
  servers. The stream does not list the tools that were offered, so "no tools" is observed, not proven.

Still not run: T20 (live patch) and T21 (1/2/4 concurrency benchmark). Copilot stays `enabled = false`
in the owner's config until the owner turns it on.
