"""Application configuration shared by every layer.

Loaded by the CLI/transport (W6) from TOML, consumed by ``service.build_service`` (W8) and the
concrete modules. Defaults are the safe ones: no remote inference, no patch application,
metadata-only cache, untrusted workspaces.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import ModelProfile


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


DEFAULT_SECRET_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "*credentials*",
    "*secret*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*.kdbx",
    ".git/**",
)


DEFAULT_REMOTE_DENY_PATTERNS: tuple[str, ...] = (
    ".agents/**",
    ".agent/**",
    ".gemini/**",
    ".claude/**",
    ".cursor/**",
    ".vscode/**",
    ".idea/**",
    ".github/**",
    "GEMINI.md",
    "AGENTS.md",
    "CLAUDE.md",
    "**/GEMINI.md",
    "**/AGENTS.md",
    "**/CLAUDE.md",
    ".mcp.json",
    "**/mcp_config.json",
    "**/.mcp.json",
    "*.code-workspace",
    "hooks.json",
    "**/hooks.json",
)


class WorkspaceSpec(_Cfg):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    #: Absolute path to the workspace root. Canonicalised by the context layer.
    root: str
    #: Trusted workspaces may run configured validation profiles (build/test commands execute
    #: repository code). Untrusted ones never execute anything.
    trusted: bool = False
    follow_symlinks: bool = False
    secret_patterns: tuple[str, ...] = DEFAULT_SECRET_PATTERNS
    extra_deny_patterns: tuple[str, ...] = ()
    respect_gitignore: bool = True
    max_file_bytes: int = Field(default=256 * 1024, ge=1)
    max_total_bytes: int = Field(default=2 * 1024 * 1024, ge=1)
    #: Never staged for remote-bound requests: agent instructions, MCP/tool configuration and other
    #: discovery surfaces that could steer or extend a remote agent.
    remote_deny_patterns: tuple[str, ...] = DEFAULT_REMOTE_DENY_PATTERNS
    #: The owner approves sending this workspace's (filtered) file content to remote providers.
    #: Remote use additionally needs the provider ``remote`` flag, ``AppConfig.allow_remote`` and
    #: the per-request ``allow_remote``. Default: never.
    allow_remote: bool = False


#: Gemini model slugs AGY may use (Gemini quota pool only; Claude/GPT-via-AGY are refused).
_AGY_MODEL_RE = r"^gemini-[a-z0-9.-]{1,60}$"


class AgySpec(_Cfg):
    """Antigravity CLI worker settings (kind = "agy"). See docs/agy.md for the verified behaviour
    these defaults rely on. There is deliberately no way to pass raw CLI flags or environment."""

    #: Absolute path to the verified ``agy`` executable (never resolved via PATH).
    executable: str
    #: Exact Gemini model slugs from ``agy models`` that routing may use, cheapest first.
    allowed_models: tuple[str, ...] = Field(min_length=1)
    #: CLI versions accepted (inclusive lower, exclusive upper bound, dotted numeric).
    min_version: str = "1.5.25"
    max_version_exclusive: str = "1.6"
    max_task_seconds: float = Field(default=600.0, gt=0, le=3600)
    max_concurrency: int = Field(default=1, ge=1, le=8)
    max_output_bytes: int = Field(default=4 * 1024 * 1024, ge=64 * 1024)
    #: Paid overage is never allowed in this phase; the literal type makes any other value invalid.
    allow_paid_overage: Literal[False] = False
    #: The account-level "AI Credit Overages" setting is not readable from the CLI (docs/agy.md);
    #: the owner must state it here. Anything other than "never" blocks dispatch.
    overage_policy_attested: Literal["never", "unverified"] = "unverified"
    overage_attested_on: str | None = None
    #: Local guard when quota cannot be observed (NOT a vendor allowance).
    unknown_quota_job_cap: int = Field(default=20, ge=0)
    quota_unknown_cooldown_seconds: float = Field(default=900.0, ge=0)
    quota_snapshot_ttl_s: float = Field(default=120.0, ge=0)
    #: Stop dispatching when any Gemini bucket's remaining fraction is at or below this value.
    min_remaining_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)
    #: Pass the task's output JSON schema via ``--json-schema`` and read ``structured_output``.
    use_json_schema: bool = True
    #: Continuation of a previous AGY conversation is not supported in P0.
    enable_continuation: Literal[False] = False

    @model_validator(mode="after")
    def _check(self) -> AgySpec:
        import re
        from pathlib import PurePath, PureWindowsPath

        exe = self.executable
        if not (PureWindowsPath(exe).is_absolute() or exe.startswith("/")):
            raise ValueError("agy.executable must be an absolute path")
        name = PurePath(exe.replace("\\", "/")).name.lower()
        if name not in ("agy", "agy.exe"):
            raise ValueError("agy.executable must point at the agy binary (not a shim, wrapper or gemini)")
        for m in self.allowed_models:
            if not re.match(_AGY_MODEL_RE, m):
                raise ValueError(f"agy model {m!r} is not a Gemini slug; only the Gemini quota pool is allowed")
        if len(set(self.allowed_models)) != len(self.allowed_models):
            raise ValueError("duplicate agy model")
        return self


#: Copilot model ids as listed by the CLI's own model picker (no inference call to list them).
_COPILOT_MODEL_RE = r"^[a-z0-9][a-z0-9.:-]{0,79}$"


class CopilotSpec(_Cfg):
    """GitHub Copilot CLI worker settings (kind = "copilot"). See docs/copilot.md. No raw flags,
    environment overrides or tokens can be configured; auth is the CLI's own stored login."""

    #: Absolute path to the verified ``copilot`` executable (never resolved via PATH).
    executable: str
    #: Dedicated COPILOT_HOME holding the worker profile's native login (never the personal one).
    worker_profile: str
    #: Model ids the router may request, cheapest first; ``auto`` is refused.
    allowed_models: tuple[str, ...] = Field(min_length=1)
    default_model: str | None = None
    min_version: str = "1.0.121"
    max_version_exclusive: str = "1.1"
    max_task_seconds: float = Field(default=600.0, gt=0, le=3600)
    max_concurrency: int = Field(default=1, ge=1, le=4)
    max_output_bytes: int = Field(default=4 * 1024 * 1024, ge=64 * 1024)
    #: Native soft session cap passed as ``--max-ai-credits`` (CLI minimum is 30).
    max_ai_credits_per_job: float = Field(default=30.0, ge=30.0)
    #: Paid additional usage is never allowed; the literal type makes any other value invalid.
    allow_paid_overage: Literal[False] = False
    allow_provider_fallback: Literal[False] = False
    #: Owner attests the GitHub account's additional paid usage is disabled ($0 budget).
    #: Anything other than "never" blocks dispatch with BILLING_POLICY_UNVERIFIED.
    overage_policy_attested: Literal["never", "unverified"] = "unverified"
    overage_attested_on: str | None = None
    quota_unknown_policy: Literal["conservative", "block"] = "conservative"
    #: Local guard when quota cannot be observed (NOT a vendor allowance).
    unknown_quota_job_cap: int = Field(default=10, ge=0)
    quota_unknown_cooldown_seconds: float = Field(default=900.0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> CopilotSpec:
        import re
        from pathlib import PurePath, PureWindowsPath

        for label, path in (("executable", self.executable), ("worker_profile", self.worker_profile)):
            if not (PureWindowsPath(path).is_absolute() or path.startswith("/")):
                raise ValueError(f"copilot.{label} must be an absolute path")
        name = PurePath(self.executable.replace("\\", "/")).name.lower()
        if name not in ("copilot", "copilot.exe"):
            raise ValueError("copilot.executable must point at the copilot binary (not a shim or wrapper)")
        for m in self.allowed_models:
            if m == "auto" or not re.match(_COPILOT_MODEL_RE, m):
                raise ValueError(f"copilot model {m!r} is not an allowed model id")
        if len(set(self.allowed_models)) != len(self.allowed_models):
            raise ValueError("duplicate copilot model")
        if self.default_model is not None and self.default_model not in self.allowed_models:
            raise ValueError("copilot.default_model must be one of allowed_models")
        return self


class ProviderSpec(_Cfg):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    kind: Literal["ollama", "openai_compat", "agy", "copilot"]
    base_url: str = "http://127.0.0.1:11434"
    #: Must be True for any non-loopback base_url. Remote use additionally requires
    #: ``AppConfig.allow_remote`` and per-request ``allow_remote``.
    remote: bool = False
    enabled: bool = True
    api_key_env: str | None = None
    request_timeout_s: float = Field(default=300.0, gt=0)
    #: Mirrors the daemon's OLLAMA_NUM_PARALLEL; the scheduler never assumes it can change it.
    server_parallel: int = Field(default=1, ge=1)
    #: Ollama only: hidden reasoning on thinking models (qwen3/qwen3.5). ``"off"`` (default) sends
    #: ``think: false`` on every chat request; without it those models spent the whole output
    #: budget thinking and returned no JSON answer. Non-thinking models accept the flag.
    #: ``"on"`` sends ``think: true``; ``"model_default"`` omits the flag.
    think: Literal["off", "on", "model_default"] = "off"
    #: Required for (and only valid with) kind = "agy".
    agy: AgySpec | None = None
    #: Required for (and only valid with) kind = "copilot".
    copilot: CopilotSpec | None = None

    @model_validator(mode="after")
    def _kind_fields(self) -> ProviderSpec:
        if self.kind == "agy":
            if self.agy is None:
                raise ValueError("kind = 'agy' requires an [providers.agy] table")
            if not self.remote:
                raise ValueError("an agy provider is a cloud worker and must set remote = true")
        elif self.agy is not None:
            raise ValueError("the agy table is only valid with kind = 'agy'")
        if self.kind == "copilot":
            if self.copilot is None:
                raise ValueError("kind = 'copilot' requires a [providers.copilot] table")
            if not self.remote:
                raise ValueError("a copilot provider is a cloud worker and must set remote = true")
        elif self.copilot is not None:
            raise ValueError("the copilot table is only valid with kind = 'copilot'")
        return self


class SchedulerSpec(_Cfg):
    global_slots: int = Field(default=2, ge=1)
    max_queue: int = Field(default=256, ge=1)
    #: Shared GPU admission budget in bytes across all pools. ``None`` = unknown hardware, fall
    #: back to fixed slot concurrency only.
    vram_budget_bytes: int | None = Field(default=None, ge=0)
    vram_margin_bytes: int = Field(default=768 * 1024 * 1024, ge=0)
    #: Seconds of waiting that raise a job's effective priority by one level.
    aging_s: float = Field(default=30.0, gt=0)


class StorageSpec(_Cfg):
    #: SQLite path; relative paths resolve against the user data dir chosen by the CLI.
    path: str = "multi_agent_delegate.sqlite"
    store_content: bool = False
    cache_ttl_s: float = Field(default=7 * 24 * 3600, gt=0)
    cache_max_entries: int = Field(default=5000, ge=0)
    allow_unresolved_model_cache: bool = False
    busy_timeout_ms: int = Field(default=5000, ge=0)
    #: Oversized task outputs are kept as retrievable artifacts for this long.
    artifact_ttl_s: float = Field(default=24 * 3600, gt=0)
    artifact_max_bytes: int = Field(default=4 * 1024 * 1024, ge=1024)


class ValidationProfileSpec(_Cfg):
    """A configured command (never model-provided). Executed as an argument vector without a
    shell, in a temporary copy of a *trusted* workspace."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    argv: tuple[str, ...] = Field(min_length=1)
    timeout_s: float = Field(default=120.0, gt=0)
    env_allowlist: tuple[str, ...] = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE")
    max_output_bytes: int = Field(default=64 * 1024, ge=1024)
    allow_network: bool = False


class LimitsSpec(_Cfg):
    max_return_tokens: int = Field(default=2000, ge=100)
    default_timeout_ms: int = Field(default=120_000, ge=100)
    default_context_tokens: int = Field(default=4096, ge=256)
    default_max_output_tokens: int = Field(default=1024, ge=16)
    max_retries: int = Field(default=1, ge=0, le=1)
    max_repairs: int = Field(default=1, ge=0, le=1)
    max_promotions: int = Field(default=1, ge=0)


class AppConfig(_Cfg):
    workspaces: tuple[WorkspaceSpec, ...] = ()
    default_workspace: str | None = None
    providers: tuple[ProviderSpec, ...] = (ProviderSpec(id="ollama", kind="ollama"),)
    #: Registry overrides/additions; discovered models not listed get conservative defaults.
    models: tuple[ModelProfile, ...] = ()
    scheduler: SchedulerSpec = SchedulerSpec()
    storage: StorageSpec = StorageSpec()
    validation_profiles: tuple[ValidationProfileSpec, ...] = ()
    limits: LimitsSpec = LimitsSpec()
    allow_remote: bool = False
    allow_patch_apply: bool = False
    #: IANA zone for calendar buckets in usage reports (stored timestamps are UTC epoch seconds).
    timezone: str = "America/New_York"

    @model_validator(mode="after")
    def _check(self) -> AppConfig:
        ids = [w.id for w in self.workspaces]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate workspace id")
        if self.default_workspace is not None and self.default_workspace not in ids:
            raise ValueError("default_workspace is not a configured workspace")
        pids = [p.id for p in self.providers]
        if len(set(pids)) != len(pids):
            raise ValueError("duplicate provider id")
        names = [v.name for v in self.validation_profiles]
        if len(set(names)) != len(names):
            raise ValueError("duplicate validation profile name")
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {self.timezone!r}") from exc
        return self

    def workspace(self, workspace_id: str) -> WorkspaceSpec | None:
        return next((w for w in self.workspaces if w.id == workspace_id), None)

    def profile(self, name: str) -> ValidationProfileSpec | None:
        return next((v for v in self.validation_profiles if v.name == name), None)
