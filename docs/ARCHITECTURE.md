# Architecture and ownership

```
MCP adapter (mcp_server) -> DelegateService (service) -> Scheduler (scheduling)
      -> ContextBuilder (context) -> Provider (providers) -> Validator (validation) -> result
                       Store (storage): cache, job metadata, metrics
```

## Dependency rule (enforced by `tests/contract/test_boundaries_and_schemas.py`)
- `contracts` imports nothing from `multi_agent_delegate`.
- `providers`, `context`, `scheduling`, `validation`, `storage` import only `contracts`.
- `service` composes those. `mcp_server` and `cli` import only `service` and `contracts`.

## Ownership
| Stream | Owns | Must not touch |
|---|---|---|
| W0 / integrator | `src/multi_agent_delegate/contracts/`, `tests/contract/`, `tests/conftest.py`, `pyproject.toml`, `uv.lock`, `schemas/`, `scripts/gen_schemas.py`, `.github/`, `PROGRESS.md`, `docs/ARCHITECTURE.md` | — |
| W1 providers | `src/multi_agent_delegate/providers/`, `tests/unit/providers/`, `tests/integration/providers/`, `docs/providers.md` | everything else |
| W2 context | `src/multi_agent_delegate/context/`, `tests/unit/context/`, `tests/security/context/`, `docs/context.md` | |
| W3 scheduling | `src/multi_agent_delegate/scheduling/`, `tests/unit/scheduling/`, `docs/scheduling.md` | |
| W4 validation | `src/multi_agent_delegate/validation/`, `tests/unit/validation/`, `tests/security/validation/`, `tests/fixtures/patches/`, `docs/validation.md` | |
| W5 storage | `src/multi_agent_delegate/storage/`, `tests/unit/storage/`, `tests/integration/storage/`, `docs/storage.md` | |
| W6 transport/CLI | `src/multi_agent_delegate/mcp_server/`, `src/multi_agent_delegate/cli/`, `tests/unit/mcp_server/`, `tests/integration/mcp_server/`, `tests/unit/cli/`, `docs/mcp.md` | |
| W7 evals | `evals/`, `tests/performance/`, `docs/evaluation.md` | |
| W8 service | `src/multi_agent_delegate/service/`, `tests/unit/service/`, `tests/integration/service/`, `docs/service.md` | |
| W9 release | `tests/e2e/`, `README.md`, `docs/` (remaining), threat model, decision log | |

Each stream's tests live in its own subfolder so there are no shared `__init__.py`/conftest collisions. A stream may add `conftest.py` only inside its own test subfolders.

## Contract changes
Workers never edit `contracts/`. If a contract is inadequate, the worker stops that part and writes a proposal (field, type, reason, compatibility) in its report. The integrator applies it on `main`, regenerates schemas, retags, and the affected streams rebase.

## Dependencies
All runtime and dev dependencies are locked in W0. A stream that needs another package reports it as a blocker; workers never run `uv add` or edit `uv.lock`.
