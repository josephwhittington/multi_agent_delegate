"""Service composition and routing (W8).

``build_service`` is the fixed entry point the transport and CLI call; it lives in ``factory``
(the composition root that wires the concrete modules).
"""

from __future__ import annotations

from multi_agent_delegate.storage.savings import resolve_scope

from .app import DelegateServiceImpl, SchedulerFactory
from .factory import build_service
from .routing import ModelRegistry, RoutingPolicy, StaticModelRegistry, discover_registry, route

__all__ = [
    "DelegateServiceImpl",
    "ModelRegistry",
    "RoutingPolicy",
    "SchedulerFactory",
    "StaticModelRegistry",
    "build_service",
    "discover_registry",
    "resolve_scope",
    "route",
]
