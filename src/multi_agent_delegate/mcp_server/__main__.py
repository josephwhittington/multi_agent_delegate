"""``multi-agent-delegate``: run the MCP server over stdio.

Transport hygiene: stdout carries only MCP frames. Logging goes to stderr and is configured before
anything else; while starting up (config, service construction) ``sys.stdout`` is redirected to
stderr so stray prints from libraries cannot corrupt the protocol stream. Once serving, the SDK's
stdio transport itself diverts fd 1 to stderr for anything that is not a frame.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import anyio

from multi_agent_delegate.contracts import AppConfig, DelegateService
from multi_agent_delegate.contracts.config_loader import ConfigError, load_config_with_source

log = logging.getLogger("multi_agent_delegate.mcp_server")

ENV_FAKE = "MULTI_AGENT_DELEGATE_FAKE_SERVICE"
ENV_LOG_LEVEL = "MULTI_AGENT_DELEGATE_LOG_LEVEL"

ServiceFactory = Callable[[AppConfig], Awaitable[DelegateService]]


def configure_logging(level: str | None = None) -> None:
    """Root logging to stderr only (idempotent: replaces handlers that point at stdout)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel((level or os.environ.get(ENV_LOG_LEVEL) or "INFO").upper())


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="multi-agent-delegate", description="multi_agent_delegate MCP server (stdio).")
    p.add_argument("--config", help="path to config.toml (overrides MULTI_AGENT_DELEGATE_CONFIG and the user file)")
    p.add_argument("--fake", action="store_true", help=f"use the deterministic fake service (or set {ENV_FAKE}=1)")
    p.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR")
    return p.parse_args(argv)


def use_fake(args: argparse.Namespace) -> bool:
    return bool(args.fake) or os.environ.get(ENV_FAKE, "").strip().lower() in ("1", "true", "yes")


async def fake_factory(config: AppConfig) -> DelegateService:
    from multi_agent_delegate.contracts.fakes import FakeDelegateService

    return FakeDelegateService()


async def real_factory(config: AppConfig) -> DelegateService:
    from multi_agent_delegate.service import build_service

    Path(config.storage.path).parent.mkdir(parents=True, exist_ok=True)
    return await build_service(config)


async def serve(config: AppConfig, factory: ServiceFactory) -> int:
    from .server import build_server

    with contextlib.redirect_stdout(sys.stderr):
        try:
            service = await factory(config)
        except NotImplementedError as e:
            log.error("service unavailable: %s (use --fake for the fake service)", e)
            return 1
        except Exception as e:
            log.exception("failed to start service: %s", type(e).__name__)
            return 1
        try:
            server = build_server(service, config)
        except Exception:
            log.exception("failed to build MCP server")
            await service.aclose()
            return 1
    log.info("multi_agent_delegate MCP server ready on stdio (%d workspace(s))", len(config.workspaces))
    try:
        await server.run_stdio_async()
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await service.aclose()
            except Exception:
                log.exception("error while closing service")
        log.info("multi_agent_delegate MCP server stopped")
    return 0


def run(argv: Sequence[str] | None = None, factory: ServiceFactory | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    with contextlib.redirect_stdout(sys.stderr):
        try:
            config, source = load_config_with_source(args.config)
        except ConfigError as e:
            log.error("configuration error: %s", e)
            return 2
    log.info("config: %s", source.describe())
    chosen = factory or (fake_factory if use_fake(args) else real_factory)
    if factory is None and use_fake(args):
        log.warning("using the FAKE delegate service (no real inference)")
    try:
        return anyio.run(serve, config, chosen)
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130


def main(argv: Sequence[str] | None = None) -> None:
    raise SystemExit(run(argv))


if __name__ == "__main__":
    main()
