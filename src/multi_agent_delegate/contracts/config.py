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


class ProviderSpec(_Cfg):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    kind: Literal["ollama", "openai_compat"]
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
        return self

    def workspace(self, workspace_id: str) -> WorkspaceSpec | None:
        return next((w for w in self.workspaces if w.id == workspace_id), None)

    def profile(self, name: str) -> ValidationProfileSpec | None:
        return next((v for v in self.validation_profiles if v.name == name), None)
