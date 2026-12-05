"""Service composition and routing (W8).

``build_service`` is the fixed entry point the transport and CLI call. W0 ships this placeholder
so W6 can code against the signature; W8/integration replaces the body.
"""

from __future__ import annotations

from local_delegate.contracts import AppConfig, DelegateService

from .app import DelegateServiceImpl, SchedulerFactory
from .routing import ModelRegistry, RoutingPolicy, StaticModelRegistry, discover_registry, route


async def build_service(config: AppConfig) -> DelegateService:
    raise NotImplementedError("build_service is provided by W8 at integration")


__all__ = [
    "DelegateServiceImpl",
    "ModelRegistry",
    "RoutingPolicy",
    "SchedulerFactory",
    "StaticModelRegistry",
    "build_service",
    "discover_registry",
    "route",
]
