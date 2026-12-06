"""Model routing (spec §5, §11): pure functions over registry profiles.

Policy, in order:
1. A profile is eligible when its provider is injected and enabled, the task type is in
   ``allowed_tasks`` and the provider is not known to be unhealthy (unknown health = eligible).
2. Remote profiles (profile flag, adapter flag or config flag) are eligible only when
   ``AppConfig.allow_remote`` AND ``TaskRequest.allow_remote``. If every otherwise-eligible
   profile is remote and remote is not authorised, routing fails with ACCESS_DENIED: there is no
   silent fallback (T10).
3. Candidates are sorted by ``rank`` (smallest validated model first), ties broken by
   ``provider_id`` then ``model_id`` so the order is deterministic.
4. ``model_hint`` (``model_id`` or ``provider_id/model_id``) is honoured only if it is already
   eligible: it becomes the first candidate and only higher-ranked models remain as promotion
   targets. An ineligible hint is ignored and reported as a warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, Provider
from multi_agent_delegate.contracts.models import ModelProfile, TaskRequest


@runtime_checkable
class ModelRegistry(Protocol):
    """Read-only view of the model registry. At integration this is backed by W1's registry
    (discovered models merged with ``AppConfig.models`` overrides)."""

    def profiles(self) -> Sequence[ModelProfile]: ...


class StaticModelRegistry:
    """Registry over a fixed list of profiles (tests, and the result of :func:`discover_registry`)."""

    def __init__(self, profiles: Sequence[ModelProfile]) -> None:
        self._profiles = tuple(profiles)

    def profiles(self) -> Sequence[ModelProfile]:
        return self._profiles


async def discover_registry(providers: Sequence[Provider], overrides: Sequence[ModelProfile]) -> StaticModelRegistry:
    """Merge each provider's discovered models with configured overrides.

    An override replaces the discovered profile with the same ``(provider_id, model_id)``. Overrides
    for models a provider did not report are dropped (discovery never pulls models), unless the
    provider's discovery failed, in which case its overrides are used as-is.
    """
    by_key = {(o.provider_id, o.model_id): o for o in overrides}
    out: list[ModelProfile] = []
    for p in providers:
        try:
            discovered = list(await p.list_models())
        except DelegateError:
            out.extend(o for o in overrides if o.provider_id == p.provider_id)
            continue
        for m in discovered:
            out.append(by_key.get((m.provider_id, m.model_id), m))
    return StaticModelRegistry(out)


@dataclass(frozen=True)
class RoutingPolicy:
    allow_remote: bool
    """``AppConfig.allow_remote``; per-request authorisation comes from the request."""
    enabled_providers: frozenset[str]
    remote_providers: frozenset[str] = frozenset()
    unhealthy_providers: frozenset[str] = frozenset()
    #: Workspaces the owner approved for remote use; ``None`` = not gated (direct construction in
    #: unit tests only - ``build`` always sets it).
    remote_workspaces: frozenset[str] | None = None

    @classmethod
    def build(
        cls, config: AppConfig, providers: Sequence[Provider], health: Mapping[str, bool] | None = None
    ) -> RoutingPolicy:
        specs = {s.id: s for s in config.providers}
        enabled = frozenset(
            p.provider_id for p in providers if specs.get(p.provider_id) is None or specs[p.provider_id].enabled
        )
        remote = frozenset(p.provider_id for p in providers if p.remote) | frozenset(
            s.id for s in config.providers if s.remote
        )
        unhealthy = frozenset(pid for pid, ok in (health or {}).items() if not ok)
        remote_ws = frozenset(w.id for w in config.workspaces if w.allow_remote)
        return cls(config.allow_remote, enabled, remote, unhealthy, remote_ws)


@dataclass(frozen=True)
class RouteDecision:
    candidates: tuple[ModelProfile, ...]
    warnings: tuple[str, ...] = field(default=())


def is_remote(profile: ModelProfile, policy: RoutingPolicy) -> bool:
    return profile.remote or profile.provider_id in policy.remote_providers


def remote_authorized(request: TaskRequest, policy: RoutingPolicy) -> bool:
    if policy.remote_workspaces is not None and request.workspace_id not in policy.remote_workspaces:
        return False
    return policy.allow_remote and request.allow_remote


def _sort_key(p: ModelProfile) -> tuple[int, str, str]:
    return (p.rank, p.provider_id, p.model_id)


def _matches_hint(p: ModelProfile, hint: str) -> bool:
    return hint in (p.model_id, f"{p.provider_id}/{p.model_id}")


def route(request: TaskRequest, profiles: Sequence[ModelProfile], policy: RoutingPolicy) -> RouteDecision:
    """Ordered candidate models for ``request``. Raises ACCESS_DENIED (remote-only candidates
    without both authorisations) or MODEL_UNAVAILABLE (nothing eligible)."""
    eligible = [
        p
        for p in profiles
        if p.provider_id in policy.enabled_providers
        and p.provider_id not in policy.unhealthy_providers
        and request.task_type in p.allowed_tasks
        and (request.allowed_providers is None or p.provider_id in request.allowed_providers)
    ]
    allowed_remote = remote_authorized(request, policy)
    candidates = sorted((p for p in eligible if allowed_remote or not is_remote(p, policy)), key=_sort_key)
    if not candidates:
        if eligible:
            raise DelegateError(
                ErrorCode.ACCESS_DENIED,
                "only remote models can serve this task and remote inference is not authorised "
                "(requires config allow_remote, request allow_remote and a workspace with allow_remote)",
            )
        raise DelegateError(
            ErrorCode.MODEL_UNAVAILABLE,
            f"no enabled, healthy model is allowed for task type {request.task_type.value}"
            + (f" within providers {list(request.allowed_providers)}" if request.allowed_providers else ""),
            retryable=False,
        )
    warnings: list[str] = []
    if request.preferred_provider is not None:
        preferred = [p for p in candidates if p.provider_id == request.preferred_provider]
        if preferred:
            candidates = [*preferred, *(p for p in candidates if p.provider_id != request.preferred_provider)]
        else:
            warnings.append("preferred_provider has no eligible model for this task; ranking used")
    if request.model_hint is not None:
        hinted = [p for p in candidates if _matches_hint(p, request.model_hint)]
        if hinted:
            first = hinted[0]
            # Promotion only ever goes up the ranking: models ranked below the hint are dropped.
            candidates = [first, *(p for p in candidates if _sort_key(p) > _sort_key(first))]
        else:
            warnings.append("model_hint ignored: not an allowed candidate for this task")
    # No silent cloud/local fallback: promotion stays with the primary provider whenever either
    # side of the hop is remote.
    primary = candidates[0]
    if is_remote(primary, policy):
        candidates = [p for p in candidates if p.provider_id == primary.provider_id]
    else:
        candidates = [p for p in candidates if not is_remote(p, policy)]
    return RouteDecision(tuple(candidates), tuple(warnings))


__all__ = [
    "ModelRegistry",
    "RouteDecision",
    "RoutingPolicy",
    "StaticModelRegistry",
    "discover_registry",
    "is_remote",
    "remote_authorized",
    "route",
]
