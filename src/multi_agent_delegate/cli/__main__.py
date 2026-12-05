"""``multi-agent-delegate-cli``: setup, diagnostics and metrics for multi_agent_delegate.

Subcommands: ``doctor``, ``config init|validate|show``, ``install-snippet``, ``stats``.
Exit codes: 0 ok, 1 operational failure (unhealthy, service error), 2 configuration/usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import anyio

from multi_agent_delegate.contracts import AppConfig, DelegateError, DelegateService
from multi_agent_delegate.contracts.config_loader import (
    ConfigError,
    data_dir,
    default_config_path,
    load_config_with_source,
    redacted_config,
)
from multi_agent_delegate.contracts.models import MetricsQuery, TaskType

from .snippet import SHELLS, SnippetError, detect_shell, install_command, project_root

ENV_FAKE = "MULTI_AGENT_DELEGATE_FAKE_SERVICE"
ServiceFactory = Callable[[AppConfig], Awaitable[DelegateService]]

EXAMPLE_CONFIG = """\
# multi_agent_delegate configuration (TOML). Every key is optional; omitted keys use safe defaults.
# Locations searched: --config PATH > %MULTI_AGENT_DELEGATE_CONFIG% > the per-user file
# (%APPDATA%\\multi_agent_delegate\\config.toml on Windows, ~/.config/multi_agent_delegate/config.toml elsewhere).

# Never send files to remote inference unless both this flag and the request allow it.
allow_remote = false
# Applying patches is a separate, opt-in permission. Tools only ever *propose* patches.
allow_patch_apply = false
# Workspace used when a tool call omits workspace_id (must match a [[workspaces]] id below).
# default_workspace = "myproj"

# Workspaces are the only directories tasks may read. Use absolute paths. In TOML, single-quoted
# literal strings keep Windows backslashes as-is; a path containing an apostrophe needs a
# double-quoted string with doubled backslashes instead, e.g. "C:\\\\Users\\\\O'Brien\\\\proj".
# [[workspaces]]
# id = "myproj"
# root = 'C:\\Users\\me\\My Projects\\myproj'
# trusted = false          # trusted workspaces may run configured validation profiles

[[providers]]
id = "ollama"
kind = "ollama"
base_url = "http://127.0.0.1:11434"
# Mirror the daemon's OLLAMA_NUM_PARALLEL; the scheduler cannot change it.
server_parallel = 1

[scheduler]
global_slots = 2
max_queue = 256
# vram_budget_bytes = 7516192768   # leave unset on unknown hardware (fixed concurrency)

[storage]
# Relative paths resolve against %LOCALAPPDATA%\\multi_agent_delegate (~/.local/share/multi_agent_delegate).
path = "multi_agent_delegate.sqlite"
store_content = false

[limits]
max_return_tokens = 2000
default_timeout_ms = 120000
default_context_tokens = 4096
default_max_output_tokens = 1024

# Commands run only for trusted workspaces, as argument vectors (no shell).
# [[validation_profiles]]
# name = "pytest"
# argv = ["uv", "run", "pytest", "-q"]
# timeout_s = 120
"""


# ---------------------------------------------------------------- service factories


async def fake_factory(config: AppConfig) -> DelegateService:
    from multi_agent_delegate.contracts.fakes import FakeDelegateService

    return FakeDelegateService()


async def real_factory(config: AppConfig) -> DelegateService:
    from multi_agent_delegate.service import build_service

    Path(config.storage.path).parent.mkdir(parents=True, exist_ok=True)
    return await build_service(config)


# ---------------------------------------------------------------- argument parsing


def _common(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    default: Any = argparse.SUPPRESS if suppress else None
    parser.add_argument("--config", default=default, help="path to config.toml")
    parser.add_argument(
        "--fake",
        action="store_true",
        default=argparse.SUPPRESS if suppress else False,
        help=f"use the deterministic fake service (or set {ENV_FAKE}=1)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="multi-agent-delegate-cli", description=__doc__.splitlines()[0] if __doc__ else None
    )
    _common(p, suppress=False)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        _common(sp, suppress=True)
        return sp

    add("doctor", "check configuration, provider health and models")

    cfg = add("config", "manage the configuration file")
    cfg_sub = cfg.add_subparsers(dest="config_command", required=True)
    init = cfg_sub.add_parser("init", help="write a commented example config")
    _common(init, suppress=True)
    init.add_argument("path", nargs="?", help="target file (default: --config or the per-user location)")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    for name, help_ in (("validate", "validate the active configuration"), ("show", "print it (secrets redacted)")):
        _common(cfg_sub.add_parser(name, help=help_), suppress=True)

    snip = add("install-snippet", "print the `claude mcp add` command for this checkout")
    snip.add_argument("--shell", choices=[*SHELLS, "all"], default=None, help="target shell (default: detect)")
    snip.add_argument("--directory", default=None, help="project directory (default: this checkout)")

    stats = add("stats", "print usage metrics as JSON")
    stats.add_argument("--since", type=float, default=None, help="epoch seconds lower bound")
    stats.add_argument("--task-type", choices=[t.value for t in TaskType], default=None)
    return p


# ---------------------------------------------------------------- commands


class Cli:
    def __init__(self, args: argparse.Namespace, factory: ServiceFactory | None, out: TextIO, err: TextIO) -> None:
        self.args = args
        self.out = out
        self.err = err
        fake = bool(getattr(args, "fake", False)) or os.environ.get(ENV_FAKE, "").strip().lower() in ("1", "true")
        self.fake = fake
        self.factory = factory or (fake_factory if fake else real_factory)

    def say(self, text: str = "") -> None:
        print(text, file=self.out)

    def warn(self, text: str) -> None:
        print(text, file=self.err)

    def load(self) -> tuple[AppConfig, str] | None:
        try:
            config, source = load_config_with_source(self.args.config)
        except ConfigError as e:
            self.warn(f"configuration error: {e}")
            return None
        return config, source.describe()

    async def _service(self, config: AppConfig) -> DelegateService | None:
        try:
            return await self.factory(config)
        except NotImplementedError as e:
            self.warn(f"service unavailable: {e} (use --fake for the fake service)")
        except DelegateError as e:
            self.warn(f"service error: {e.code}: {e.safe_message}")
        except Exception as e:
            self.warn(f"service failed to start: {type(e).__name__}: {e}")
        return None

    # -- doctor

    def doctor(self) -> int:
        loaded = self.load()
        if loaded is None:
            return 2
        config, source = loaded
        self.say("multi_agent_delegate doctor")
        self.say(f"  config:     {source}")
        ddir = data_dir()
        self.say(f"  data dir:   {ddir} ({'exists' if ddir.is_dir() else 'will be created'})")
        self.say(f"  database:   {config.storage.path}")
        self.say(f"  remote:     {'ALLOWED' if config.allow_remote else 'disabled'}")
        self.say(f"  workspaces: {len(config.workspaces)} (default: {config.default_workspace or 'none'})")
        for w in config.workspaces:
            state = "ok" if Path(w.root).is_dir() else "MISSING"
            self.say(f"    - {w.id}: {w.root} [{state}] trusted={str(w.trusted).lower()}")
        self.say(f"  service:    {'FAKE (no real inference)' if self.fake else 'real'}")
        return anyio.run(self._doctor_service, config)

    async def _doctor_service(self, config: AppConfig) -> int:
        service = await self._service(config)
        if service is None:
            self.say("result: FAIL (service could not be created)")
            return 1
        try:
            health = list(await service.health())
            try:
                models = list(await service.list_models())
            except DelegateError as e:
                models = []
                self.say(f"  models:     error {e.code}: {e.safe_message}")
        except DelegateError as e:
            self.say(f"  providers:  error {e.code}: {e.safe_message}")
            self.say("result: FAIL (health check failed)")
            return 1
        finally:
            await service.aclose()
        self.say("  providers:")
        for h in health:
            mark = "OK  " if h.healthy else "FAIL"
            extra = f" version={h.version}" if h.version else ""
            loaded = f" loaded={','.join(h.loaded_models)}" if h.loaded_models else ""
            detail = f" ({h.detail})" if h.detail else ""
            self.say(f"    [{mark}] {h.provider_id}{extra}{loaded}{detail}")
        self.say(f"  models:     {len(models)}")
        for m in models:
            caps = m.capabilities
            self.say(
                f"    - {m.provider_id}/{m.model_id} ctx={caps.max_context_tokens} out={caps.max_output_tokens} "
                f"concurrency={m.concurrency_cap}{' REMOTE' if m.remote else ''}"
            )
        if not any(h.healthy for h in health):
            self.say("result: FAIL (no healthy provider)")
            return 1
        self.say("result: OK")
        return 0

    # -- config

    def config(self) -> int:
        cmd = self.args.config_command
        if cmd == "init":
            return self.config_init()
        loaded = self.load()
        if loaded is None:
            return 2
        config, source = loaded
        if cmd == "validate":
            self.say(f"OK: {source}")
            self.say(
                f"  {len(config.workspaces)} workspace(s), {len(config.providers)} provider(s), "
                f"{len(config.validation_profiles)} validation profile(s)"
            )
            return 0
        self.say(json.dumps({"source": source, "config": redacted_config(config)}, indent=2))
        return 0

    def config_init(self) -> int:
        target = Path(self.args.path or self.args.config or default_config_path()).expanduser()
        if target.exists() and not self.args.force:
            self.warn(f"refusing to overwrite existing {target} (use --force)")
            return 1
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(EXAMPLE_CONFIG, encoding="utf-8", newline="\n")
        except OSError as e:
            self.warn(f"cannot write {target}: {e}")
            return 1
        self.say(f"wrote {target}")
        return 0

    # -- install-snippet

    def install_snippet(self) -> int:
        directory = Path(self.args.directory).resolve() if self.args.directory else project_root()
        shells = SHELLS if self.args.shell == "all" else (self.args.shell or detect_shell(),)
        try:
            for shell in shells:
                if len(shells) > 1:
                    self.say(f"{'REM' if shell == 'cmd' else '#'} {shell}")
                self.say(install_command(directory, shell))
        except SnippetError as e:
            self.warn(f"cannot build command: {e}")
            return 2
        if len(shells) == 1:
            self.warn(f"(command for {shells[0]}; use --shell powershell|cmd|bash|all for others)")
        return 0

    # -- stats

    def stats(self) -> int:
        loaded = self.load()
        if loaded is None:
            return 2
        return anyio.run(self._stats, loaded[0])

    async def _stats(self, config: AppConfig) -> int:
        service = await self._service(config)
        if service is None:
            return 1
        try:
            task_type = TaskType(self.args.task_type) if self.args.task_type else None
            summary = await service.metrics(MetricsQuery(since=self.args.since, task_type=task_type))
        except DelegateError as e:
            self.warn(f"metrics error: {e.code}: {e.safe_message}")
            return 1
        finally:
            await service.aclose()
        self.say(json.dumps(summary.model_dump(mode="json"), indent=2))
        return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    factory: ServiceFactory | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    cli = Cli(args, factory, out or sys.stdout, err or sys.stderr)
    handlers: dict[str, Callable[[], int]] = {
        "doctor": cli.doctor,
        "config": cli.config,
        "install-snippet": cli.install_snippet,
        "stats": cli.stats,
    }
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
