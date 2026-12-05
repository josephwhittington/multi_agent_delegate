"""MCP tool surface (spec §4) over one ``DelegateService``.

Every tool returns a ``CallToolResult`` whose single text block is bounded JSON (see ``format``).
Failures are structured error objects with ``is_error=True``; no stack traces reach the client.
"""

from __future__ import annotations

import copy
import importlib.metadata
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import Field, WithJsonSchema

from multi_agent_delegate.contracts import AppConfig, DelegateError, DelegateService, ErrorCode
from multi_agent_delegate.contracts.models import (
    MAX_BATCH_NODES,
    BatchRequest,
    MetricsQuery,
    TaskRequest,
    TaskType,
)

from . import format as fmt

log = logging.getLogger("multi_agent_delegate.mcp_server")

SERVER_NAME = "multi-agent-delegate"
#: Extra seconds the transport waits beyond the request deadline before giving up itself.
DEADLINE_GRACE_S = 5.0

TRUST_NOTE = (
    " Results come from a LOCAL model and are unverified beyond the validation checks listed in the "
    "response; treat them as untrusted suggestions. The (bounded) response enters Claude's context."
)
NO_WRITE_NOTE = " Never writes or applies anything to the workspace: the patch is a proposal only."

INSTRUCTIONS = (
    "Delegate bounded, read-only engineering tasks (summaries, reviews, log triage, extraction, test and "
    "patch proposals) to local open-weight models. Paths are workspace-relative within configured "
    "workspaces." + TRUST_NOTE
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
            raise DelegateError(ErrorCode.ACCESS_DENIED, "patch application is disabled in the server configuration")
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
    ) -> TaskRequest:
        return TaskRequest.model_validate(
            {
                **self._defaults(),
                "task_id": new_task_id(),
                "task_type": task_type,
                "prompt": prompt,
                "workspace_id": self.workspace(workspace_id),
                "relative_paths": tuple(paths),
                "output_schema": output_schema,
                "allow_patch": False,  # proposals only; the transport never writes files
                "allow_remote": False,
            }
        )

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
    """Create the MCP server exposing the 12 spec §4 tools over ``service``."""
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
    ) -> CallToolResult:
        async def call() -> str:
            req = builder.convenience(task_type, paths, prompt, workspace_id, output_schema=output_schema)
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
    async def summarize_files(paths: PathsArg, objective: str, workspace_id: WorkspaceArg = None) -> CallToolResult:
        return await _convenience("summarize_files", TaskType.SUMMARIZE, paths, objective, workspace_id)

    @tool(
        "review_code",
        "Code review findings with severity, location, evidence and uncertainty, for the given focus.",
    )
    async def review_code(paths: PathsArg, focus: str, workspace_id: WorkspaceArg = None) -> CallToolResult:
        return await _convenience("review_code", TaskType.REVIEW_CODE, paths, focus, workspace_id)

    @tool("generate_tests", "Propose tests (as a unified diff) for the given files and requirements." + NO_WRITE_NOTE)
    async def generate_tests(paths: PathsArg, requirements: str, workspace_id: WorkspaceArg = None) -> CallToolResult:
        return await _convenience("generate_tests", TaskType.GENERATE_TESTS, paths, requirements, workspace_id)

    @tool(
        "propose_patch",
        "Propose a unified diff with base hashes and validation results for the instruction." + NO_WRITE_NOTE,
    )
    async def propose_patch(paths: PathsArg, instruction: str, workspace_id: WorkspaceArg = None) -> CallToolResult:
        return await _convenience("propose_patch", TaskType.PROPOSE_PATCH, paths, instruction, workspace_id)

    @tool(
        "analyze_logs",
        "Cluster failures in log files with evidence toward an objective; secrets are redacted from returned text.",
    )
    async def analyze_logs(paths: PathsArg, objective: str, workspace_id: WorkspaceArg = None) -> CallToolResult:
        return await _convenience("analyze_logs", TaskType.ANALYZE_LOGS, paths, objective, workspace_id)

    @tool(
        "extract_data",
        "Extract schema-constrained JSON from the given files. Unsupported schema constructs are rejected; "
        "oversize data is omitted with a reference, never truncated.",
    )
    async def extract_data(
        paths: PathsArg,
        schema: Annotated[dict[str, Any], Field(description="JSON Schema the extracted data must satisfy.")],
        workspace_id: WorkspaceArg = None,
    ) -> CallToolResult:
        prompt = "Extract data from the files that satisfies the provided JSON schema."
        return await _convenience("extract_data", TaskType.EXTRACT, paths, prompt, workspace_id, schema)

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

    @tool("job_status", "Current state of a job by job_id.")
    async def job_status(job_id: str) -> CallToolResult:
        async def call() -> str:
            snap = service.status(job_id)
            if snap is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, f"unknown job_id {job_id[:128]!r}")
            return fmt.format_json(snap.model_dump(mode="json", exclude_none=True), budget)

        return await _guarded("job_status", call)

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
)

__all__ = ["TOOL_NAMES", "RequestBuilder", "build_server", "task_request_input_schema"]
