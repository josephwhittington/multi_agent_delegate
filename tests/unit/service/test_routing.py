from __future__ import annotations

import pytest

from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, ProviderSpec
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider
from multi_agent_delegate.contracts.models import ModelProfile, TaskRequest, TaskType
from multi_agent_delegate.service.routing import (
    ModelRegistry,
    RoutingPolicy,
    StaticModelRegistry,
    discover_registry,
    is_remote,
    route,
)


def req(**kw: object) -> TaskRequest:
    base: dict[str, object] = {"task_id": "t", "task_type": TaskType.SUMMARIZE, "prompt": "p", "workspace_id": "ws"}
    base.update(kw)
    return TaskRequest(**base)  # type: ignore[arg-type]


def prof(model: str, rank: int = 0, provider: str = "p", **kw: object) -> ModelProfile:
    return ModelProfile(provider_id=provider, model_id=model, rank=rank, **kw)  # type: ignore[arg-type]


POLICY = RoutingPolicy(allow_remote=False, enabled_providers=frozenset({"p", "q"}))


def ids(decision_candidates: tuple[ModelProfile, ...]) -> list[str]:
    return [p.model_id for p in decision_candidates]


def test_sorted_by_rank_with_deterministic_ties() -> None:
    profiles = [prof("c", 2), prof("b", 0, "q"), prof("a", 0, "q"), prof("z", 0, "p")]
    assert ids(route(req(), profiles, POLICY).candidates) == ["z", "a", "b", "c"]


def test_filters_task_type_disabled_and_unhealthy() -> None:
    profiles = [
        prof("only-classify", 0, allowed_tasks=frozenset({TaskType.CLASSIFY})),
        prof("other-provider", 0, "zzz"),
        prof("sick", 0, "q"),
        prof("ok", 5),
    ]
    policy = RoutingPolicy(False, frozenset({"p", "q"}), unhealthy_providers=frozenset({"q"}))
    assert ids(route(req(), profiles, policy).candidates) == ["ok"]


@pytest.mark.parametrize(
    ("cfg", "rq", "remote_used"),
    [(False, False, False), (True, False, False), (False, True, False), (True, True, True)],
)
def test_remote_needs_both_authorisations(cfg: bool, rq: bool, remote_used: bool) -> None:
    profiles = [prof("remote", 0, remote=True), prof("local", 1)]
    policy = RoutingPolicy(cfg, frozenset({"p"}))
    got = ids(route(req(allow_remote=rq), profiles, policy).candidates)
    assert got == (["remote", "local"] if remote_used else ["local"])


def test_remote_only_candidates_denied() -> None:
    profiles = [prof("r", provider="q")]
    policy = RoutingPolicy(False, frozenset({"q"}), remote_providers=frozenset({"q"}))
    with pytest.raises(DelegateError) as ei:
        route(req(allow_remote=True), profiles, policy)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


def test_nothing_eligible_is_model_unavailable() -> None:
    with pytest.raises(DelegateError) as ei:
        route(req(), [prof("x", provider="nope")], POLICY)
    assert ei.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert not ei.value.retryable


@pytest.mark.parametrize("hint", ["mid", "p/mid"])
def test_hint_honoured_and_only_promotes_upwards(hint: str) -> None:
    profiles = [prof("small", 0), prof("mid", 1), prof("big", 2)]
    d = route(req(model_hint=hint), profiles, POLICY)
    assert ids(d.candidates) == ["mid", "big"]
    assert d.warnings == ()


def test_hint_not_allowed_is_ignored_with_warning() -> None:
    profiles = [prof("small", 0), prof("remote", 1, remote=True)]
    d = route(req(model_hint="remote"), profiles, POLICY)
    assert ids(d.candidates) == ["small"]
    assert d.warnings
    assert "model_hint ignored" in d.warnings[0]


def test_policy_build_from_config() -> None:
    clock = FakeClock()
    providers = [
        FakeProvider(clock, provider_id="a"),
        FakeProvider(clock, provider_id="b", remote=True),
        FakeProvider(clock, provider_id="c"),
    ]
    cfg = AppConfig(
        allow_remote=True,
        providers=(
            ProviderSpec(id="a", kind="ollama", enabled=False),
            ProviderSpec(id="c", kind="openai_compat", remote=True),
        ),
    )
    policy = RoutingPolicy.build(cfg, providers, {"b": False, "c": True})
    assert policy.allow_remote
    assert policy.enabled_providers == frozenset({"b", "c"})
    assert policy.remote_providers == frozenset({"b", "c"})
    assert policy.unhealthy_providers == frozenset({"b"})
    assert is_remote(prof("m", provider="c"), policy)
    assert not is_remote(prof("m", provider="a"), policy)


async def test_discover_registry_merges_overrides() -> None:
    clock = FakeClock()
    p = FakeProvider(clock, provider_id="p", models=[prof("m1"), prof("m2")])

    class Broken(FakeProvider):
        async def list_models(self):  # type: ignore[no-untyped-def]
            raise DelegateError(ErrorCode.PROVIDER_ERROR, "down")

    b = Broken(clock, provider_id="b")
    overrides = [prof("m2", rank=9), prof("not-installed"), prof("cfg", provider="b")]
    reg = await discover_registry([p, b], overrides)
    assert isinstance(reg, ModelRegistry)
    got = [(m.provider_id, m.model_id, m.rank) for m in reg.profiles()]
    assert got == [("p", "m1", 0), ("p", "m2", 9), ("b", "cfg", 0)]


def test_static_registry() -> None:
    r = StaticModelRegistry([prof("a")])
    assert [m.model_id for m in r.profiles()] == ["a"]
