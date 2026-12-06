"""Data-driven model registry (spec §5).

Precedence for a discovered model, highest first:

1. a configured ``ModelProfile`` (``AppConfig.models``) with the same provider and model id; fields the
   configuration leaves unset (digest, quantization, weights estimate) are filled from discovery;
2. a provisional entry from ``default_profiles.json`` with the exact same model id: supplies only the
   operational estimates (concurrency cap, rank, disk weights). Capabilities still come from metadata;
3. conservative defaults: concurrency 1, context capped at ``UNKNOWN_CONTEXT_CAP``, last in routing order.

Exception to 2-3: a profile discovered from a **remote** adapter (e.g. AGY) is kept as declared. Its
capabilities, concurrency cap and rank come from that adapter's configuration (allowed-model order,
``max_concurrency``), not from local metadata, and no VRAM estimate applies.

Capabilities are never inferred from a model name. Without configuration, structured output, tools
and vision are only enabled when provider metadata reports them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any, Literal

from multi_agent_delegate.contracts import AppConfig, DelegateError, ModelCapabilities, ModelProfile, Provider

UNKNOWN_CONTEXT_CAP = 4096
UNKNOWN_CONCURRENCY = 1
UNKNOWN_RANK = 1000

ProfileSource = Literal["configured", "provisional", "discovered"]


@dataclass(frozen=True)
class ProvisionalProfile:
    """One row of the spec §5 candidate table. Estimates only; never validated capacity."""

    model_id: str
    disk_weights_bytes: int | None
    concurrency_cap: int
    concurrency_range: tuple[int, int]
    rank: int
    task_focus: tuple[str, ...] = ()


def _parse_provisional(raw: dict[str, Any]) -> ProvisionalProfile:
    lo, hi = raw.get("concurrency_range", (raw["concurrency_cap"], raw["concurrency_cap"]))
    return ProvisionalProfile(
        model_id=str(raw["model_id"]),
        disk_weights_bytes=int(raw["disk_weights_bytes"]) if raw.get("disk_weights_bytes") is not None else None,
        concurrency_cap=max(1, int(raw["concurrency_cap"])),
        concurrency_range=(int(lo), int(hi)),
        rank=int(raw["rank"]),
        task_focus=tuple(str(t) for t in raw.get("task_focus", ())),
    )


def load_default_profiles() -> tuple[ProvisionalProfile, ...]:
    """Load the shipped provisional table (``default_profiles.json``)."""
    text = resources.files(__package__).joinpath("default_profiles.json").read_text("utf-8")
    data = json.loads(text)
    return tuple(_parse_provisional(p) for p in data["profiles"])


def conservative_capabilities(caps: ModelCapabilities, context_cap: int = UNKNOWN_CONTEXT_CAP) -> ModelCapabilities:
    """Keep metadata-reported feature flags, cap the context window."""
    ctx = min(caps.max_context_tokens, context_cap)
    return caps.model_copy(update={"max_context_tokens": ctx, "max_output_tokens": min(caps.max_output_tokens, ctx)})


class ModelRegistry:
    def __init__(
        self,
        configured: Sequence[ModelProfile] = (),
        provisional: Sequence[ProvisionalProfile] | None = None,
    ) -> None:
        self._configured = {(p.provider_id, p.model_id): p for p in configured}
        self._provisional = {p.model_id: p for p in (load_default_profiles() if provisional is None else provisional)}
        self._merged: dict[tuple[str, str], ModelProfile] = {}
        self._sources: dict[tuple[str, str], ProfileSource] = {}
        self._discovered: set[tuple[str, str]] = set()
        self.last_errors: dict[str, str] = {}

    @classmethod
    def from_config(cls, config: AppConfig, *, use_provisional: bool = True) -> ModelRegistry:
        return cls(config.models, None if use_provisional else ())

    # ------------------------------------------------------------ merging

    def _merge_one(self, d: ModelProfile) -> tuple[ModelProfile, ProfileSource]:
        key = (d.provider_id, d.model_id)
        configured = self._configured.get(key)
        if configured is not None:
            fill = {
                "digest": configured.digest or d.digest,
                "quantization": configured.quantization or d.quantization,
                "estimated_weights_bytes": configured.estimated_weights_bytes or d.estimated_weights_bytes,
                "remote": configured.remote or d.remote,
            }
            return configured.model_copy(update=fill), "configured"
        if d.remote:
            return d, "discovered"
        base = d.model_copy(
            update={
                "capabilities": conservative_capabilities(d.capabilities),
                "concurrency_cap": UNKNOWN_CONCURRENCY,
                "rank": UNKNOWN_RANK,
            }
        )
        prov = self._provisional.get(d.model_id)
        if prov is None:
            return base, "discovered"
        return (
            base.model_copy(
                update={
                    "concurrency_cap": prov.concurrency_cap,
                    "rank": prov.rank,
                    "estimated_weights_bytes": d.estimated_weights_bytes or prov.disk_weights_bytes,
                }
            ),
            "provisional",
        )

    def merge(
        self, discovered: Sequence[ModelProfile], provider_ids: Sequence[str] | None = None
    ) -> list[ModelProfile]:
        """Replace the discovered set for ``provider_ids`` (default: providers present in
        ``discovered``) and return the merged view of all available models."""
        refreshed = set(provider_ids) if provider_ids is not None else {d.provider_id for d in discovered}
        for key in [k for k in self._discovered if k[0] in refreshed]:
            self._discovered.discard(key)
            self._merged.pop(key, None)
            self._sources.pop(key, None)
        for d in discovered:
            key = (d.provider_id, d.model_id)
            self._merged[key], self._sources[key] = self._merge_one(d)
            self._discovered.add(key)
        return self.available()

    async def refresh(self, providers: Sequence[Provider]) -> list[ModelProfile]:
        """Discover models from every provider. A failing provider is recorded in ``last_errors``
        and its previously discovered models are dropped (they may be gone)."""
        self.last_errors = {}
        for provider in providers:
            try:
                found = await provider.list_models()
            except DelegateError as exc:
                self.last_errors[provider.provider_id] = exc.code.value
                found = []
            self.merge(found, provider_ids=[provider.provider_id])
        return self.available()

    # ------------------------------------------------------------ queries

    @staticmethod
    def _order(profiles: Sequence[ModelProfile]) -> list[ModelProfile]:
        # Spec §11: smallest validated model first. Within equal rank (e.g. several unknown
        # models at UNKNOWN_RANK) prefer the smaller known weight size; unknown size sorts last.
        # Never infer anything from the model name; ids are only the final deterministic tie-break.
        def key(p: ModelProfile) -> tuple[int, int, int, str, str]:
            size = p.estimated_weights_bytes
            return (p.rank, size is None, size or 0, p.provider_id, p.model_id)

        return sorted(profiles, key=key)

    def available(self) -> list[ModelProfile]:
        """Merged profiles of discovered models, in routing order (rank ascending)."""
        return self._order([self._merged[k] for k in self._discovered])

    def profiles(self) -> list[ModelProfile]:
        """Available models plus configured models not (yet) discovered."""
        extra = [p for k, p in self._configured.items() if k not in self._discovered]
        return self._order([*self.available(), *extra])

    def missing_configured(self) -> list[ModelProfile]:
        return self._order([p for k, p in self._configured.items() if k not in self._discovered])

    def is_available(self, provider_id: str, model_id: str) -> bool:
        return (provider_id, model_id) in self._discovered

    def get(self, provider_id: str, model_id: str) -> ModelProfile | None:
        key = (provider_id, model_id)
        return self._merged.get(key) or self._configured.get(key)

    def resolve(self, provider_id: str, model_id: str) -> ModelProfile:
        """Known profile, else conservative defaults for an unknown model."""
        known = self.get(provider_id, model_id)
        if known is not None:
            return known
        return ModelProfile(
            provider_id=provider_id,
            model_id=model_id,
            concurrency_cap=UNKNOWN_CONCURRENCY,
            rank=UNKNOWN_RANK,
            capabilities=conservative_capabilities(ModelCapabilities()),
        )

    def source(self, provider_id: str, model_id: str) -> ProfileSource | None:
        key = (provider_id, model_id)
        if key in self._sources:
            return self._sources[key]
        return "configured" if key in self._configured else None

    def is_provisional(self, provider_id: str, model_id: str) -> bool:
        return self.source(provider_id, model_id) == "provisional"

    def provisional_entry(self, model_id: str) -> ProvisionalProfile | None:
        return self._provisional.get(model_id)
