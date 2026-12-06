"""MCP tool surface (spec §4) over one ``DelegateService``.

Every tool returns a ``CallToolResult`` whose single text block is bounded JSON (see ``format``).
Failures are structured error objects with ``is_error=True``; no stack traces reach the client.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.metadata
import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import Field, WithJsonSchema

from multi_agent_delegate.contracts import AppConfig, DelegateError, DelegateService, ErrorCode
from multi_agent_delegate.contracts.models import (
    MAX_BATCH_NODES,
    BatchRequest,
    MetricsQuery,
    SavingsQuery,
    TaskRequest,
    TaskType,
    WorkerKind,
)
from multi_agent_delegate.service import resolve_scope
from multi_agent_delegate.service.flows import collect_disjoint_patches, patch_paths, recheck_patch

from . import format as fmt

log = logging.getLogger("multi_agent_delegate.mcp_server")

SERVER_NAME = "multi-agent-delegate"
#: Extra seconds the transport waits beyond the request deadline before giving up itself.
DEADLINE_GRACE_S = 5.0

TRUST_NOTE = (
    " Results come from a delegated worker model (LOCAL by default; a remote worker such as AGY only when "
    "the request sets allow_remote and the server and workspace permit it) and are unverified beyond the "
    "validation checks listed in the response; treat them as untrusted suggestions. The (bounded) "
    "response enters Claude's context."
)
NO_WRITE_NOTE = " Never writes or applies anything to the workspace: the patch is a proposal only."

INSTRUCTIONS = (
    "Delegate bounded, read-only engineering tasks (summaries, reviews, log triage, extraction, test and "
    "patch proposals) to local open-weight models, or - opt-in per request with allow_remote - to the "
    "Antigravity CLI worker (preferred_provider='agy') on the owner's subscription (never paid credits). "
    "Paths are workspace-relative within configured workspaces. Use submit_task + job_status for long "
    "jobs, get_artifact for outputs too large for one response, get_token_savings at wrap-up. "
    "Orchestrator tips (docs/mcp.md 'Orchestrator guide'): propose_patch returns a diff - keep "
    "allow_patch=false (true means server-side apply and is refused); for AGY set allow_remote=true, "
    "allowed_providers=['agy'] and a workspace that allows remote; the worker sees only relative_paths, "
    "so list every file it must read; wait for submitted jobs without frequent job_status polling; an "
    "MCP reconnect kills in-flight jobs." + TRUST_NOTE
)


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline ``$ref``s into ``$defs`` so a model schema can be embedded as one property."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                merged = {
                    **walk(copy.deepcopy(defs[ref.split("/")[-1]])),
                    **{k: v for k, v in node.items() if k != "$ref"},
                }
                return merged
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    out: dict[str, Any] = walk(schema)
    return out


def task_request_input_schema() -> dict[str, Any]:
    """TaskRequest schema with ``task_id``/``workspace_id`` optional (the server fills them)."""
    s = _inline_refs(TaskRequest.model_json_schema())
    s["required"] = [r for r in s.get("required", []) if r not in ("task_id", "workspace_id")]
    s["description"] = (
        "A TaskRequest. task_id defaults to a fresh id; workspace_id defaults to the configured "
        "default_workspace; limits default to the server configuration."
    )
    return s


_REQ_SCHEMA = task_request_input_schema()
RequestArg = Annotated[dict[str, Any], WithJsonSchema(_REQ_SCHEMA)]
TasksArg = Annotated[
    list[dict[str, Any]],
    WithJsonSchema({"type": "array", "items": _REQ_SCHEMA, "minItems": 1, "maxItems": MAX_BATCH_NODES}),
]
PathsArg = Annotated[list[str], Field(description="Workspace-relative file paths.", min_length=1)]
WorkspaceArg = Annotated[
    str | None, Field(description="Configured workspace id; defaults to the server's default_workspace.")
]
RemoteArg = Annotated[
    bool,
    Field(description="Allow a remote worker (e.g. AGY) for this task; also needs server + workspace permission."),
]
ProviderArg = Annotated[
    str | None, Field(description="Provider id to use (e.g. 'agy'); with it set, routing never leaves that provider.")
]
SessionArg = Annotated[str | None, Field(description="Orchestrator session id, groups usage for get_token_savings.")]


def _ok(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)])


def _err(payload: dict[str, Any]) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=fmt.dumps(payload))], is_error=True)


def new_task_id() -> str:
    return uuid.uuid4().hex


class RequestBuilder:
    """Turns tool arguments into validated contract requests using the app configuration."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def workspace(self, workspace_id: str | None) -> str:
        ws = workspace_id or self.config.default_workspace
        if not ws:
            raise DelegateError(
                ErrorCode.INVALID_INPUT,
                "workspace_id is required: none was given and no default_workspace is configured",
            )
        if self.config.workspace(ws) is None:
            known = ", ".join(w.id for w in self.config.workspaces) or "none"
            raise DelegateError(ErrorCode.INVALID_INPUT, f"unknown workspace_id {ws!r}; configured: {known}")
        return ws

    def _defaults(self) -> dict[str, Any]:
        lim = self.config.limits
        return {
            "context_tokens": lim.default_context_tokens,
            "max_output_tokens": lim.default_max_output_tokens,
            "timeout_ms": lim.default_timeout_ms,
        }

    def _check_permissions(self, req: TaskRequest) -> TaskRequest:
        if req.allow_remote and not self.config.allow_remote:
            raise DelegateError(ErrorCode.ACCESS_DENIED, "remote inference is disabled in the server configuration")
        if req.allow_patch and not self.config.allow_patch_apply:
            raise DelegateError(
                ErrorCode.ACCESS_DENIED,
                "patch application is disabled in the server configuration; propose_patch still returns "
                "a diff - resend with allow_patch=false and apply it yourself",
            )
        return req

    def from_dict(self, raw: dict[str, Any]) -> TaskRequest:
        data = {**self._defaults(), **raw}
        data["task_id"] = raw.get("task_id") or new_task_id()
        data["workspace_id"] = self.workspace(raw.get("workspace_id"))
        return self._check_permissions(TaskRequest.model_validate(data))

    def convenience(
        self,
        task_type: TaskType,
        paths: list[str],
        prompt: str,
        workspace_id: str | None,
        *,
        output_schema: dict[str, Any] | None = None,
        allow_remote: bool = False,
        provider: str | None = None,
        session_id: str | None = None,
    ) -> TaskRequest:
        req = TaskRequest.model_validate(
            {
                **self._defaults(),
                "task_id": new_task_id(),
                "task_type": task_type,
                "prompt": prompt,
                "workspace_id": self.workspace(workspace_id),
                "relative_paths": tuple(paths),
                "output_schema": output_schema,
                "allow_patch": False,  # proposals only; the transport never writes files
                "allow_remote": allow_remote,
                "preferred_provider": provider,
                "allowed_providers": (provider,) if provider else None,
                "orchestrator_session_id": session_id,
            }
        )
        return self._check_permissions(req)

    def batch(self, tasks: list[dict[str, Any]], fail_fast: bool) -> BatchRequest:
        if not tasks:
            raise DelegateError(ErrorCode.INVALID_INPUT, "tasks must contain at least one request")
        if len(tasks) > MAX_BATCH_NODES:
            raise DelegateError(ErrorCode.INVALID_INPUT, f"at most {MAX_BATCH_NODES} tasks per batch")
        return BatchRequest(
            batch_id=f"batch-{new_task_id()}",
            tasks=tuple(self.from_dict(t) for t in tasks),
            fail_fast=fail_fast,
        )


def parse_since(since: float | str | None) -> float | None:
    if since is None or since == "":
        return None
    if isinstance(since, int | float):
        return float(since)
    try:
        return float(since)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(since)
    except ValueError as e:
        raise DelegateError(ErrorCode.INVALID_INPUT, "since must be epoch seconds or an ISO-8601 timestamp") from e
    return dt.timestamp()


def _deadline_s(timeout_ms: float) -> float:
    return timeout_ms / 1000.0 + DEADLINE_GRACE_S


async def _guarded(name: str, call: Callable[[], Awaitable[str]]) -> CallToolResult:
    try:
        return _ok(await call())
    except Exception as exc:  # every failure becomes a structured error, never a traceback
        if isinstance(exc, DelegateError):
            log.info("tool %s failed: %s", name, exc.code)
        else:
            log.info("tool %s rejected/failed: %s", name, type(exc).__name__, exc_info=not _is_input_error(exc))
        return _err(fmt.error_from_exception(exc))


def _is_input_error(exc: BaseException) -> bool:
    from pydantic import ValidationError

    return isinstance(exc, ValidationError)


def _version() -> str:
    try:
        return importlib.metadata.version("multi-agent-delegate")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - source checkout without install
        return "0+unknown"


def build_server(service: DelegateService, config: AppConfig) -> MCPServer[Any]:
    """Create the MCP server exposing the spec §4 tools plus the AGY-milestone tools over ``service``."""
    server: MCPServer[Any] = MCPServer(name=SERVER_NAME, instructions=INSTRUCTIONS, version=_version())
    builder = RequestBuilder(config)
    budget = config.limits.max_return_tokens

    async def run_task(req: TaskRequest) -> str:
        log.info("task %s type=%s workspace=%s", req.task_id, req.task_type.value, req.workspace_id)
        with anyio.fail_after(_deadline_s(req.timeout_ms)):
            result = await service.execute(req)
        return fmt.format_result(result, budget)

    def tool(name: str, description: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return server.tool(name=name, description=description + TRUST_NOTE, structured_output=False)

    async def _convenience(
        name: str,
        task_type: TaskType,
        paths: list[str],
        prompt: str,
        workspace_id: str | None,
        output_schema: dict[str, Any] | None = None,
        *,
        allow_remote: bool = False,
        provider: str | None = None,
        session_id: str | None = None,
    ) -> CallToolResult:
        async def call() -> str:
            req = builder.convenience(
                task_type,
                paths,
                prompt,
                workspace_id,
                output_schema=output_schema,
                allow_remote=allow_remote,
                provider=provider,
                session_id=session_id,
            )
            return await run_task(req)

        return await _guarded(name, call)

    @tool("delegate_task", "Run one bounded task (any task_type) on a local model and return its validated result.")
    async def delegate_task(request: RequestArg) -> CallToolResult:
        async def call() -> str:
            return await run_task(builder.from_dict(request))

        return await _guarded("delegate_task", call)

    @tool(
        "delegate_batch",
        "Run several independent tasks, or a DAG via dependency_ids (refer to explicit task_ids), in parallel. "
        "Results keep request order, ids and independent status; a failed prerequisite blocks only its "
        "dependents unless fail_fast is true.",
    )
    async def delegate_batch(tasks: TasksArg, fail_fast: bool = False) -> CallToolResult:
        async def call() -> str:
            batch = builder.batch(tasks, fail_fast)
            log.info("batch %s with %d task(s)", batch.batch_id, len(batch.tasks))
            with anyio.fail_after(min(3600.0, sum(_deadline_s(t.timeout_ms) for t in batch.tasks))):
                result = await service.execute_batch(batch)
            return fmt.format_batch(result, budget)

        return await _guarded("delegate_batch", call)

    @tool("summarize_files", "Source-grounded concise summary of the given files toward an objective.")
    async def summarize_files(
        paths: PathsArg,
        objective: str,
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        return await _convenience(
            "summarize_files",
            TaskType.SUMMARIZE,
            paths,
            objective,
            workspace_id,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool(
        "review_code",
        "Code review findings with severity, location, evidence and uncertainty, for the given focus.",
    )
    async def review_code(
        paths: PathsArg,
        focus: str,
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        return await _convenience(
            "review_code",
            TaskType.REVIEW_CODE,
            paths,
            focus,
            workspace_id,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool("generate_tests", "Propose tests (as a unified diff) for the given files and requirements." + NO_WRITE_NOTE)
    async def generate_tests(
        paths: PathsArg,
        requirements: str,
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        return await _convenience(
            "generate_tests",
            TaskType.GENERATE_TESTS,
            paths,
            requirements,
            workspace_id,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool(
        "propose_patch",
        "Propose a unified diff with base hashes and validation results for the instruction." + NO_WRITE_NOTE,
    )
    async def propose_patch(
        paths: PathsArg,
        instruction: str,
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        return await _convenience(
            "propose_patch",
            TaskType.PROPOSE_PATCH,
            paths,
            instruction,
            workspace_id,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool(
        "analyze_logs",
        "Cluster failures in log files with evidence toward an objective; secrets are redacted from returned text.",
    )
    async def analyze_logs(
        paths: PathsArg,
        objective: str,
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        return await _convenience(
            "analyze_logs",
            TaskType.ANALYZE_LOGS,
            paths,
            objective,
            workspace_id,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool(
        "extract_data",
        "Extract schema-constrained JSON from the given files. Unsupported schema constructs are rejected; "
        "oversize data is omitted with a reference, never truncated.",
    )
    async def extract_data(
        paths: PathsArg,
        schema: Annotated[dict[str, Any], Field(description="JSON Schema the extracted data must satisfy.")],
        workspace_id: WorkspaceArg = None,
        allow_remote: RemoteArg = False,
        provider: ProviderArg = None,
        session_id: SessionArg = None,
    ) -> CallToolResult:
        prompt = "Extract data from the files that satisfies the provided JSON schema."
        return await _convenience(
            "extract_data",
            TaskType.EXTRACT,
            paths,
            prompt,
            workspace_id,
            schema,
            allow_remote=allow_remote,
            provider=provider,
            session_id=session_id,
        )

    @tool("list_models", "List local models known to the configured providers with capabilities and limits.")
    async def list_models() -> CallToolResult:
        async def call() -> str:
            models = await service.list_models()
            body = {"models": [m.model_dump(mode="json", exclude_none=True) for m in models]}
            return fmt.format_json(body, budget, list_key="models")

        return await _guarded("list_models", call)

    @tool(
        "get_usage_stats",
        "Aggregated delegation metrics. Token savings are estimates, not billing data.",
    )
    async def get_usage_stats(
        since: Annotated[
            float | str | None, Field(description="Epoch seconds or ISO-8601 timestamp lower bound.")
        ] = None,
        task_type: Annotated[TaskType | None, Field(description="Restrict to one task type.")] = None,
    ) -> CallToolResult:
        async def call() -> str:
            query = MetricsQuery(since=parse_since(since), task_type=task_type)
            summary = await service.metrics(query)
            return fmt.format_json(summary.model_dump(mode="json"), budget)

        return await _guarded("get_usage_stats", call)

    def _ext(name: str) -> Any:
        fn = getattr(service, name, None)
        if fn is None:
            raise DelegateError(ErrorCode.INVALID_INPUT, f"{name} is not supported by this service")
        return fn

    @tool(
        "submit_task",
        "Start one task in the background and return its job_id at once (same request shape as delegate_task). "
        "Poll with job_status (it returns the result when done); cancel with cancel_job. A repeated "
        "idempotency_key returns the original job instead of running again.",
    )
    async def submit_task(request: RequestArg) -> CallToolResult:
        async def call() -> str:
            req = builder.from_dict(request)
            job_id, replay = await _ext("submit")(req)
            if replay is not None:
                return fmt.format_result(replay, budget)
            return fmt.dumps({"job_id": job_id, "task_id": req.task_id, "status": "queued"})

        return await _guarded("submit_task", call)

    @tool("job_status", "Current state of a job by job_id; includes the bounded result once it has finished.")
    async def job_status(job_id: str) -> CallToolResult:
        async def call() -> str:
            snap = service.status(job_id)
            result_fn = getattr(service, "result", None)
            result = await result_fn(job_id) if result_fn is not None else None
            if result is not None:
                return fmt.format_result(result, budget)
            if snap is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, f"unknown job_id {job_id[:128]!r}")
            return fmt.format_json(snap.model_dump(mode="json", exclude_none=True), budget)

        return await _guarded("job_status", call)

    @tool(
        "get_artifact",
        "Read a stored full output (e.g. a long diff) by artifact id from a result's artifact_refs, in pages. "
        "Returns content, total_chars and next_offset (null at the end).",
    )
    async def get_artifact(
        artifact_id: str,
        offset: Annotated[int, Field(ge=0, description="Character offset to start from.")] = 0,
        max_chars: Annotated[int, Field(ge=100, le=20000, description="Page size in characters.")] = 5000,
    ) -> CallToolResult:
        async def call() -> str:
            page_chars = min(max_chars, max(100, budget * 3 - 600))
            art = await _ext("get_artifact")(artifact_id[:64], offset, page_chars)
            if art is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, "unknown or expired artifact id")
            return fmt.dumps(art)

        return await _guarded("get_artifact", call)

    @tool(
        "check_patch_set",
        "Check finished patch proposals (by job_id, in priority order) together before integrating: "
        "rejects proposals that touch a file an earlier one already touches (case-insensitive), and "
        "re-runs the static patch checks, including that every hunk still applies, against the "
        "workspace as it is now. Read-only: never writes or applies anything.",
    )
    async def check_patch_set(
        job_ids: Annotated[
            list[str],
            Field(
                min_length=1,
                max_length=16,
                description="Job ids of finished propose_patch/generate_tests jobs, highest priority first.",
            ),
        ],
        workspace_id: WorkspaceArg = None,
    ) -> CallToolResult:
        async def call() -> str:
            ws_id = workspace_id or config.default_workspace
            ws = config.workspace(ws_id) if ws_id else None
            if ws is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, "unknown workspace")
            root = Path(await asyncio.to_thread(os.path.realpath, ws.root))
            result_fn = getattr(service, "result", None)
            found = []
            by_task: dict[str, str] = {}
            by_task_result = {}
            skipped: list[dict[str, Any]] = []
            for jid in dict.fromkeys(raw_id[:128] for raw_id in job_ids):  # dedupe, keep priority order
                r = await result_fn(jid) if result_fn is not None else None
                if r is None:
                    skipped.append({"job_id": jid, "task_id": None, "reason": "unknown or unfinished job"})
                    continue
                found.append(r)
                by_task[r.task_id] = jid
                by_task_result[r.task_id] = r
            patch_set = collect_disjoint_patches(found)
            for tid, status in patch_set.skipped:
                skipped.append(
                    {
                        "job_id": by_task[tid],
                        "task_id": tid,
                        "reason": f"not a succeeded patch proposal (status {status.value})",
                    }
                )
            accepted: list[dict[str, Any]] = []
            invalid: list[dict[str, Any]] = []
            for tid, out in patch_set.accepted:
                check = await asyncio.to_thread(recheck_patch, out, by_task_result[tid], ws, root)
                if check.passed:
                    accepted.append({"job_id": by_task[tid], "task_id": tid, "paths": list(patch_paths(out.diff))})
                else:
                    invalid.append(
                        {
                            "job_id": by_task[tid],
                            "task_id": tid,
                            "failed_checks": [
                                {"name": c.name, "detail": c.detail} for c in check.checks if not c.passed
                            ],
                        }
                    )
            conflicts = [
                {
                    "job_id": by_task[tid],
                    "task_id": tid,
                    "conflicts_with_job_id": by_task[earlier],
                    "paths": list(paths),
                }
                for tid, earlier, paths in patch_set.conflicts
            ]
            return fmt.dumps(
                {
                    "workspace_id": ws.id,
                    "accepted": accepted,
                    "invalid": invalid,
                    "conflicts": conflicts,
                    "skipped": skipped,
                }
            )

        return await _guarded("check_patch_set", call)

    @tool(
        "list_providers",
        "Configured workers with kind (local/agy), remote flag, enabled state, allowed models and last "
        "observed quota. Read-only; makes no model calls.",
    )
    async def list_providers() -> CallToolResult:
        async def call() -> str:
            snaps = _ext("quota_snapshots")() if hasattr(service, "quota_snapshots") else {}
            rows = []
            for spec in config.providers:
                row: dict[str, Any] = {
                    "id": spec.id,
                    "kind": spec.kind,
                    "remote": spec.remote,
                    "enabled": spec.enabled,
                }
                if spec.agy is not None:
                    row["allowed_models"] = list(spec.agy.allowed_models)
                    row["max_concurrency"] = spec.agy.max_concurrency
                    row["overage_policy"] = spec.agy.overage_policy_attested
                    row["paid_overage_allowed"] = False
                if spec.id in snaps:
                    row["quota"] = snaps[spec.id].model_dump(mode="json", exclude_none=True)
                rows.append(row)
            body = {
                "providers": rows,
                "allow_remote": config.allow_remote,
                "remote_workspaces": [w.id for w in config.workspaces if w.allow_remote],
            }
            return fmt.format_json(body, budget, list_key="providers")

        return await _guarded("list_providers", call)

    @tool(
        "provider_health",
        "Check each worker now: CLI version, sign-in, billing policy, quota per window and cooldown. "
        "Runs only status commands (no model calls, no quota spent).",
    )
    async def provider_health() -> CallToolResult:
        async def call() -> str:
            health = await service.health()
            snaps = _ext("quota_snapshots")() if hasattr(service, "quota_snapshots") else {}
            rows = []
            for h in health:
                row = h.model_dump(mode="json", exclude_none=True)
                if h.provider_id in snaps:
                    row["quota"] = snaps[h.provider_id].model_dump(mode="json", exclude_none=True)
                rows.append(row)
            return fmt.format_json({"providers": rows}, budget, list_key="providers")

        return await _guarded("provider_health", call)

    @tool(
        "get_token_savings",
        "Read-only report of delegated work: measured worker tokens (local and AGY kept separate), Claude "
        "orchestration overhead, and ESTIMATED net Claude tokens avoided against an opt-in baseline, with "
        "coverage. No model calls or network. Not billing data and not remaining Claude quota.",
    )
    async def get_token_savings(
        scope: Annotated[
            Literal["session", "today", "7d", "30d", "lifetime", "range"] | None,
            Field(description="Default: session if session_id is given, else today."),
        ] = None,
        session_id: SessionArg = None,
        start_at: Annotated[str | None, Field(description="ISO-8601 or epoch seconds (scope=range).")] = None,
        end_at: Annotated[str | None, Field(description="ISO-8601 or epoch seconds, exclusive (scope=range).")] = None,
        worker_kind: Literal["local", "agy", "copilot", "gemini", "all"] = "local",
        model: str | None = None,
        breakdown_by: Literal["provider", "model", "task_type", "day"] = "model",
        page_size: Annotated[int, Field(ge=1, le=100)] = 20,
        cursor: str | None = None,
    ) -> CallToolResult:
        async def call() -> str:
            eff_scope = scope or ("session" if session_id else "today")
            if eff_scope == "session" and not session_id:
                raise DelegateError(ErrorCode.INVALID_INPUT, "scope 'session' needs session_id")
            start, end = resolve_scope(
                eff_scope,
                now=datetime.now().timestamp(),
                tz=config.timezone,
                start_at=parse_since(start_at),
                end_at=parse_since(end_at),
            )
            kinds: dict[str, tuple[WorkerKind, ...] | None] = {
                "local": ("local",),
                "agy": ("agy",),
                "copilot": ("copilot",),
                "gemini": ("agy", "gemini_cli"),
                "all": None,
            }
            try:
                offset = int(cursor) if cursor else 0
            except ValueError as e:
                raise DelegateError(ErrorCode.INVALID_INPUT, "invalid cursor") from e
            q = SavingsQuery(
                start_at=start,
                end_at=end,
                session_id=session_id if eff_scope == "session" else None,
                worker_kinds=kinds[worker_kind],
                model=model,
                breakdown_by=breakdown_by,
                timezone=config.timezone,
                page_size=page_size,
                offset=max(0, offset),
            )
            report = await _ext("token_savings")(q, scope=eff_scope, worker_kind_label=worker_kind)
            return fmt.format_json(report.model_dump(mode="json", exclude_none=True), budget, list_key="breakdown")

        return await _guarded("get_token_savings", call)

    @tool("cancel_job", "Request cancellation of a queued or running job. Returns whether it was cancelled.")
    async def cancel_job(job_id: str) -> CallToolResult:
        async def call() -> str:
            cancelled = await service.cancel(job_id)
            return fmt.dumps({"job_id": job_id[:128], "cancelled": cancelled})

        return await _guarded("cancel_job", call)

    return server


TOOL_NAMES = (
    "delegate_task",
    "delegate_batch",
    "summarize_files",
    "review_code",
    "generate_tests",
    "propose_patch",
    "analyze_logs",
    "extract_data",
    "list_models",
    "get_usage_stats",
    "job_status",
    "cancel_job",
    "submit_task",
    "get_artifact",
    "check_patch_set",
    "list_providers",
    "provider_health",
    "get_token_savings",
)

__all__ = ["TOOL_NAMES", "RequestBuilder", "build_server", "task_request_input_schema"]
