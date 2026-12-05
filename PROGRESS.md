# Implementation progress

Spec: Local LLM Delegation Engine v1.0 (2026-12-05). Integrator: main session. Updated on every merge.

Status legend: ⬜ not started · 🟨 in progress · ✅ gate passed (evidence below) · ❌ failed · ⏸ not runnable here

## Workstreams
| Stream | Branch | Status | Acceptance evidence | Blockers |
|---|---|---|---|---|
| W0 contracts/scaffold/CI | main | ✅ | G0: uv sync --locked 0; ruff check 0; ruff format --check 0; mypy --strict 0 (17 files); schemas --check 0; pytest tests/contract 83 passed (after config/parser additions) | — |
| W1 providers | feature/W1 | 🟨 | | |
| W2 context security | feature/W2 | 🟨 | | |
| W3 scheduler/DAG | feature/W3 | 🟨 | | |
| W4 validation | feature/W4 | 🟨 | | |
| W5 storage/telemetry | feature/W5 → main | ✅ merged | Integrator rerun on main after merge: ruff 0, format 0, mypy 0, schemas 0, pytest 192 passed, storage coverage 99% (464 stmts, 0 missed). Agent also ran a fault-injection check proving T11 can fail. | none |
| W6 MCP/CLI | feature/W6 | 🟨 | | |
| W7 evaluation | feature/W7 | 🟨 | | |
| W8 service/routing | feature/W8 | 🟨 | | |
| W9 integration/release | main | ⬜ | | |

## Gates
| Gate | Status | Evidence |
|---|---|---|
| G0 install/lint/types/contracts | ✅ | 2026-12-05, Windows, see W0 row |
| G1 per-PR tests + coverage | ⬜ | |
| G2 Linux + Windows CI | ⏸ Linux | Repo is local only; workflow exists but has not run on Linux. Windows runs locally. |
| G3 security | ⬜ | |
| G4 live 3070 Ti | ⬜ | |
| G5 clean install / Claude Code | ⬜ | |

## Acceptance tests T01–T15
| Test | Owner | Location | Status |
|---|---|---|---|
| T01 cap 2 of 4 | W3 | | ⬜ |
| T02 cancel queued/running | W3 | | ⬜ |
| T03 DAG ordering/blocking | W3 | | ⬜ |
| T04 duplicate/cyclic DAG | W3 | | ⬜ |
| T05 traversal/junction | W2 | | ⬜ |
| T06 malformed JSON repair/escalate | W4/W8 | | ⬜ |
| T07 stale hash / forbidden patch | W4 | | ⬜ |
| T08 failing test + timeout kill | W4 | | ⬜ |
| T09 cache invalidation | W5/W8 | tests/integration/storage/test_cache.py::test_T09_* (store side) | 🟨 store ✅, service pending |
| T10 remote denied | W1/W8 | | ⬜ |
| T11 metrics redaction | W5 | tests/integration/storage/test_metrics_redaction.py::test_T11_* | ✅ |
| T12 MCP subprocess | W6 | | ⬜ |
| T13 batch output ordering | W8 | | ⬜ |
| T14 overload retry, expiry | W3/W8 | | ⬜ |
| T15 live Ollama Qwen 4B | W1/live | | ⬜ |

## Environment
- Windows 11 Pro, RTX 3070 Ti 8 GB, NVIDIA driver 610.88
- uv 0.13.13, CPython 3.12.16
- Ollama installed; pulled `qwen3:4b` (2.5 GB), `qwen2.5-coder:3b` (1.9 GB)

## Log
- 2026-12-05 W0: contracts, fakes, boundary test, schemas, CI written. G0 passed locally on Windows (74 contract tests).
- 2026-12-05 W0 amendment before any worker started: added AppConfig, OutputParser protocol, DelegateService.health/aclose, ServiceFactory, service.build_service placeholder. G0 rerun: all 0, 83 contract tests.
- 2026-12-05 Wave 1: worktrees ../local_delegate-W1..W8 created from contracts-v1 (401b6ca); 8 background agents launched, one per stream.
- 2026-12-05 Merged W5 (2d4d590). Integration notes: service must call `SqliteStore.recover_interrupted()` once at startup; `put_cache` refusals are silent (protocol has no signal); optional proposal: add `purge_cache`/`recover_interrupted` to Store protocol. pynvml not installed — GPU probe tested only against a fake module.
