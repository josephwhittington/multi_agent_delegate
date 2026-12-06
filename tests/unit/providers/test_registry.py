"""Data-driven registry: configured > provisional > conservative; never name-based capabilities."""

from __future__ import annotations

import json
from importlib import resources

import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    DelegateError,
    ErrorCode,
    ModelCapabilities,
    ModelProfile,
    TaskType,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider
from multi_agent_delegate.providers import (
    UNKNOWN_CONCURRENCY,
    UNKNOWN_CONTEXT_CAP,
    UNKNOWN_RANK,
    ModelRegistry,
    ProvisionalProfile,
    load_default_profiles,
)


def _disc(model_id: str, provider_id: str = "ollama", **caps: object) -> ModelProfile:
    return ModelProfile(
        provider_id=provider_id,
        model_id=model_id,
        digest="d-" + model_id,
        quantization="Q4_K_M",
        estimated_weights_bytes=123,
        capabilities=ModelCapabilities(**caps),
    )


def test_default_profiles_match_spec_table() -> None:
    profiles = {p.model_id: p for p in load_default_profiles()}
    assert list(profiles) == [
        "qwen2.5-coder:3b",
        "qwen3:4b",
        "qwen3.5:4b-q4_K_M",
        "granite4:7b-a1b-h",
        "qwen2.5-coder:7b",
        "deepseek-r1:7b",
        "qwen3.5:9b",
    ]
    assert profiles["qwen3:4b"].concurrency_cap == 2
    assert profiles["qwen3:4b"].concurrency_range == (2, 4)
    assert profiles["qwen3.5:9b"].concurrency_cap == 1
    assert profiles["qwen2.5-coder:7b"].disk_weights_bytes == 4_700_000_000
    ranks = [p.rank for p in profiles.values()]
    assert ranks == sorted(ranks)
    for p in profiles.values():
        assert p.concurrency_range[0] == p.concurrency_cap, "cap must be the conservative lower bound"
        assert {TaskType(t) for t in p.task_focus}


def test_default_profiles_file_is_marked_provisional() -> None:
    raw = json.loads(
        resources.files("multi_agent_delegate.providers").joinpath("default_profiles.json").read_text("utf-8")
    )
    assert raw["provisional"] is True
    assert "not runtime memory" in raw["note"].lower()
    assert all("capabilities" not in p for p in raw["profiles"])


def test_unknown_discovered_model_gets_conservative_defaults() -> None:
    reg = ModelRegistry()
    [m] = reg.merge([_disc("mystery:13b", max_context_tokens=131072, max_output_tokens=8192)])
    assert m.concurrency_cap == UNKNOWN_CONCURRENCY == 1
    assert m.capabilities.max_context_tokens == UNKNOWN_CONTEXT_CAP == 4096
    assert m.capabilities.max_output_tokens == 4096
    assert m.capabilities.structured_output is False
    assert m.rank == UNKNOWN_RANK
    assert m.digest == "d-mystery:13b"
    assert reg.source("ollama", "mystery:13b") == "discovered"


def test_unknown_model_keeps_metadata_reported_structured_output() -> None:
    [m] = ModelRegistry().merge([_disc("mystery", structured_output=True, max_context_tokens=2048)])
    assert m.capabilities.structured_output is True
    assert m.capabilities.max_context_tokens == 2048


@pytest.mark.parametrize("name", ["qwen2.5-coder:7b", "deepseek-r1:7b", "qwen3:4b", "qwen2.5-coder:7b-instruct-q8"])
def test_no_capability_inferred_from_name(name: str) -> None:
    [m] = ModelRegistry().merge([_disc(name)])
    assert m.capabilities.structured_output is False
    assert m.capabilities.tools is False
    assert m.capabilities.vision is False


def test_provisional_entry_supplies_only_operational_estimates() -> None:
    reg = ModelRegistry()
    [m] = reg.merge([_disc("qwen3:4b", tools=True, max_context_tokens=262144)])
    assert m.concurrency_cap == 2
    assert m.rank == 1
    assert m.capabilities.tools is True  # from metadata
    assert m.capabilities.max_context_tokens == 4096  # still capped
    assert m.estimated_weights_bytes == 123  # discovered beats provisional disk estimate
    assert reg.is_provisional("ollama", "qwen3:4b")
    assert reg.provisional_entry("qwen3:4b") is not None


def test_provisional_requires_exact_id() -> None:
    reg = ModelRegistry()
    reg.merge([_disc("qwen3:4b-instruct")])
    assert not reg.is_provisional("ollama", "qwen3:4b-instruct")
    assert reg.resolve("ollama", "qwen3:4b-instruct").concurrency_cap == 1


def test_provisional_disk_estimate_used_when_discovery_has_none() -> None:
    d = ModelProfile(provider_id="ollama", model_id="qwen3.5:9b")
    [m] = ModelRegistry().merge([d])
    assert m.estimated_weights_bytes == 6_600_000_000


def test_configured_profile_overrides_and_is_filled_from_discovery() -> None:
    configured = ModelProfile(
        provider_id="ollama",
        model_id="qwen3:4b",
        concurrency_cap=4,
        rank=-1,
        capabilities=ModelCapabilities(structured_output=True, max_context_tokens=16384),
        allowed_tasks=frozenset({TaskType.SUMMARIZE}),
    )
    reg = ModelRegistry.from_config(AppConfig(models=(configured,)))
    [m] = reg.merge([_disc("qwen3:4b", max_context_tokens=262144)])
    assert m.concurrency_cap == 4
    assert m.rank == -1
    assert m.capabilities.max_context_tokens == 16384
    assert m.capabilities.structured_output is True
    assert m.allowed_tasks == frozenset({TaskType.SUMMARIZE})
    assert m.digest == "d-qwen3:4b"
    assert m.quantization == "Q4_K_M"
    assert reg.source("ollama", "qwen3:4b") == "configured"


def test_configured_override_is_per_provider() -> None:
    configured = ModelProfile(provider_id="lmstudio", model_id="qwen3:4b", concurrency_cap=3)
    reg = ModelRegistry([configured])
    [m] = reg.merge([_disc("qwen3:4b", provider_id="ollama")])
    assert m.concurrency_cap == 2  # provisional, not the other provider's config


def test_configured_but_not_discovered() -> None:
    configured = ModelProfile(provider_id="ollama", model_id="absent:1b", concurrency_cap=2)
    reg = ModelRegistry([configured], provisional=())
    reg.merge([_disc("present")])
    assert [p.model_id for p in reg.available()] == ["present"]
    assert [p.model_id for p in reg.missing_configured()] == ["absent:1b"]
    assert {p.model_id for p in reg.profiles()} == {"present", "absent:1b"}
    assert not reg.is_available("ollama", "absent:1b")
    assert reg.get("ollama", "absent:1b") == configured
    assert reg.source("ollama", "absent:1b") == "configured"
    assert reg.source("ollama", "never") is None


def test_merge_replaces_previous_discovery_per_provider() -> None:
    reg = ModelRegistry(provisional=())
    reg.merge([_disc("a"), _disc("b"), _disc("x", provider_id="other")])
    reg.merge([_disc("b")])
    assert [(p.provider_id, p.model_id) for p in reg.available()] == [("ollama", "b"), ("other", "x")]
    assert reg.get("ollama", "a") is None


def test_available_sorted_by_rank() -> None:
    reg = ModelRegistry()
    reg.merge([_disc("zzz"), _disc("qwen3.5:9b"), _disc("qwen2.5-coder:3b")])
    assert [p.model_id for p in reg.available()] == ["qwen2.5-coder:3b", "qwen3.5:9b", "zzz"]


def test_resolve_unknown_is_conservative() -> None:
    m = ModelRegistry().resolve("p", "nothing")
    assert m.concurrency_cap == 1
    assert m.capabilities.max_context_tokens == 4096
    assert m.capabilities.structured_output is False


def test_from_config_without_provisional() -> None:
    reg = ModelRegistry.from_config(AppConfig(), use_provisional=False)
    [m] = reg.merge([_disc("qwen3:4b")])
    assert m.concurrency_cap == 1
    assert reg.provisional_entry("qwen3:4b") is None


def test_custom_provisional_entries() -> None:
    reg = ModelRegistry(provisional=[ProvisionalProfile("x", None, 3, (3, 3), 5)])
    [m] = reg.merge([_disc("x")])
    assert (m.concurrency_cap, m.rank) == (3, 5)


class _Broken:
    provider_id = "broken"
    remote = False

    async def list_models(self) -> list[ModelProfile]:
        raise DelegateError(ErrorCode.PROVIDER_ERROR, "down")


async def test_refresh_records_failures_and_drops_stale(clock: FakeClock) -> None:
    good = FakeProvider(clock, provider_id="good")
    reg = ModelRegistry(provisional=())
    reg.merge([_disc("stale", provider_id="broken")])
    result = await reg.refresh([good, _Broken()])  # type: ignore[list-item]
    assert {p.model_id for p in result} == {"fake-small", "fake-large"}
    assert reg.last_errors == {"broken": "PROVIDER_ERROR"}
    assert not reg.is_available("broken", "stale")


def test_equal_rank_prefers_smaller_known_weights_then_unknown_last() -> None:
    from multi_agent_delegate.contracts.models import ModelProfile
    from multi_agent_delegate.providers.registry import ModelRegistry

    def p(mid: str, size: int | None) -> ModelProfile:
        return ModelProfile(provider_id="x", model_id=mid, rank=1000, estimated_weights_bytes=size)

    ordered = ModelRegistry._order([p("a-unknown", None), p("z-small", 1_000), p("b-big", 9_000)])
    assert [m.model_id for m in ordered] == ["z-small", "b-big", "a-unknown"]


def test_remote_adapter_profile_kept_as_declared() -> None:
    """AGY declares caps, concurrency and rank from its own config; clamping them to the unknown-local
    defaults (4096 ctx, rank 1000) made every non-trivial AGY request fail with CONTEXT_OVERFLOW."""
    declared = [
        ModelProfile(
            provider_id="agy",
            model_id=m,
            capabilities=ModelCapabilities(
                structured_output=True, max_context_tokens=200_000, max_output_tokens=32_768
            ),
            concurrency_cap=2,
            remote=True,
            rank=i,
        )
        for i, m in enumerate(["gemini-low", "gemini-high"])
    ]
    reg = ModelRegistry()
    merged = reg.merge(declared)
    assert merged == declared
    assert reg.source("agy", "gemini-low") == "discovered"
