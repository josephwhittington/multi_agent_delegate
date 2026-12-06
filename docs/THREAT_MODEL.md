# Threat model

## Assets
Source code and secrets in configured workspaces; the user's machine (files outside workspaces,
processes, network); the integrity of what Claude is told (results must not be falsely "verified").

## Trust boundaries and adversaries
| Input | Trust | Adversary model |
|---|---|---|
| MCP tool arguments | Semi-trusted (comes from Claude, which may be steered by prompt injection elsewhere) | Hostile paths, oversized requests, remote/patch flags |
| Workspace file contents | **Untrusted data** | Prompt injection in comments/logs, junction/symlink tricks, huge or binary files |
| Model output | **Untrusted** | Malformed JSON, fabricated evidence, malicious diffs, instructions to run commands |
| Config file | Trusted (user-owned) | — |
| Validation profile commands | Trusted *only* for workspaces marked `trusted` | Repository code they execute is not sandboxed |

## Controls (with tests)
| Threat | Control | Evidence |
|---|---|---|
| Path traversal, absolute/UNC/device paths, ADS, reserved names | Request validator + context path policy; deny before any read | `tests/security/context/test_t05_access.py` (T05), Hypothesis properties |
| Symlink/junction escape, swap races | No following by default; lstat→open→fstat identity check; re-resolution after read | same; `test_file_swapped_between_lstat_and_open` |
| Secret disclosure | Secret patterns never opened; log redaction; telemetry stores ids/metrics only | `test_secrets_never_opened`, T11 tests, e2e `test_secrets_and_injection_never_reach_provider_or_storage` |
| Prompt injection in files | File text placed only in a delimited data section; system prompt says it is data; model output never triggers tools or commands | `tests/unit/service/test_prompts.py`, e2e injection test, 8 eval injection cases |
| Fabricated evidence / false success | Evidence must match supplied path, line range and SHA-256; schema validation; bounded repair → promotion → `needs_escalation` | T06 tests, e2e `test_flow_D_review_evidence_must_be_grounded` |
| Malicious diffs | Path/escape/forbidden-file/binary/size checks, base-hash match, in-memory `patch_applies` dry run for every patch (including remote/AGY diffs on untrusted workspaces), case-insensitive overlap rejection (`check_patch_set`); applied only to a temp copy | T07: 22 malicious fixtures, tree byte-identical before/after |
| Command execution from model text | Commands only from configured profiles; argv, no shell; sanitised env; timeout kills process tree; untrusted workspaces never execute | T08 tests; e2e `test_flow_E_untrusted_workspace_never_executes` |
| Data exfiltration to the network | Only provider HTTP client; non-loopback refused unless provider `remote` + config + request all allow | T10 (8 flag combinations), e2e remote test |
| Resource exhaustion | Bounded queue, slot and VRAM admission, deadlines, output caps, batch ≤ 64 nodes | T01–T04, T14 |
| AGY: unapproved upload to Google | Four opt-ins (provider, config, workspace, request) before any content is staged; agent/tool config never staged for remote | `tests/integration/test_agy_worker.py::test_T05_*`, `test_T14_*` (secrets, `.agents/` excluded) |
| AGY: worker acts on the machine (shell, writes, MCP, URLs) | Empty temp CWD; prompt via stdin only; per-run `--settings` with `toolPermission: strict` and deny rules; result discarded unless `permission_mode == strict` | G0 live probes (docs/agy.md); `tests/unit/providers/test_agy.py` T19/T20 |
| AGY: paid usage | `allow_paid_overage` cannot be true; `useG1Credits: false` pinned per run; dispatch blocked until overage policy attested; any credit mention blocks the provider | T04/T11 in `test_agy.py` |
| AGY: retry storm / quota burn | Admission from `agy usage --json`; cooldown on quota/rate errors; unknown-quota job guard; cross-process SQLite leases | T09/T10/T22 in `test_agy.py`, `tests/integration/storage/test_agent_tables.py` |
| AGY: orphaned CLI process | Shared process runner: Job Object + taskkill tree kill on timeout/cancel/task cancel; lease kept (slot quarantined) if the kill is unconfirmed | `tests/unit/process/test_runner.py`, `test_T07_cancel_kills_cli_process` |

## Residual risks (accepted, documented)
- **Not a sandbox.** Trusted validation profiles run repository code with the user's rights.
  `allow_network = false` on profiles is **not enforced**. Use OS isolation for untrusted code.
- **Windows TOCTOU.** No `O_NOFOLLOW`/`openat`; a parent swapped for a junction and restored
  between checks could go undetected. Identity checks catch persistent swaps. Hard links to files
  outside the root are not detectable.
- **Job Object race.** A grandchild spawned before Job assignment whose parent exits normally may
  escape reaping on Windows.
- **Redaction is pattern-based.** Unknown credential formats can pass; validation profile output is
  not redacted beyond path replacement.
- **Results reach Claude.** Local inference does not keep results local: everything returned
  enters the MCP client's context.
- **AGY is not OS-contained on Windows.** Deny rules come from AGY itself; `search_web` cannot be
  denied (a query derived from prompt content may reach Google Search). The account's AI Credit
  Overages setting is attested by the owner, not verified. See docs/agy.md.
