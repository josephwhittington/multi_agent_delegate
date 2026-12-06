"""Unit tests for CopilotCreditPolicy."""

from __future__ import annotations

import asyncio

import pytest

from multi_agent_delegate.contracts.config import CopilotSpec
from multi_agent_delegate.contracts.errors import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import QuotaObservation
from multi_agent_delegate.providers.copilot_quota import CopilotCreditPolicy


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self._now = now

    def monotonic(self) -> float:
        return self._now

    def now(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        self._now += max(0.0, seconds)

    def advance(self, seconds: float) -> None:
        self._now += seconds


class FakeLeaser:
    def __init__(self, *, yield_on_get: bool = False) -> None:
        self.states: dict[str, QuotaObservation] = {}
        self._yield_on_get = yield_on_get

    async def acquire_slot(self, pool: str, capacity: int, ttl_s: float) -> str | None:
        return "lease-1"

    async def release_slot(self, lease_id: str) -> None:
        return None

    async def get_quota_state(self, provider_id: str) -> QuotaObservation | None:
        if self._yield_on_get:
            await asyncio.sleep(0)
        return self.states.get(provider_id)

    async def put_quota_state(self, observation: QuotaObservation) -> None:
        self.states[observation.provider_id] = observation


def _make_cfg(**overrides: object) -> CopilotSpec:
    defaults: dict[str, object] = {
        "executable": "/usr/bin/copilot",
        "worker_profile": "/tmp/copilot-worker",
        "allowed_models": ("gpt-5-mini",),
        "overage_policy_attested": "never",
    }
    defaults.update(overrides)
    return CopilotSpec(**defaults)  # type: ignore[arg-type]


def test_unverified_billing_blocks() -> None:
    async def run() -> None:
        policy = CopilotCreditPolicy(_make_cfg(overage_policy_attested="unverified"), "copilot", FakeClock())
        assert not policy.billing_verified()
        with pytest.raises(DelegateError) as exc_info:
            await policy.admit()
        assert exc_info.value.code is ErrorCode.BILLING_POLICY_UNVERIFIED

    asyncio.run(run())


def test_admit_returns_configured_cap() -> None:
    async def run() -> None:
        policy = CopilotCreditPolicy(_make_cfg(max_ai_credits_per_job=45.0), "copilot", FakeClock())
        assert policy.billing_verified()
        assert await policy.admit() == 45.0
        snap = policy.snapshot()
        assert snap.provider_id == "copilot"
        assert snap.source == "application"

    asyncio.run(run())


def test_exhausted_until_reset_and_unknown_reset_cooldown() -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        policy = CopilotCreditPolicy(_make_cfg(quota_unknown_cooldown_seconds=600.0), "copilot", clock)
        await policy.record_exhausted(1200.0, "quota hit with secret ghp_1234567890abcdef")
        snap = policy.snapshot()
        assert snap.state == "exhausted"
        assert snap.cooldown_until == 1200.0
        assert "ghp_1234567890abcdef" not in snap.detail
        assert "[REDACTED]" in snap.detail

        with pytest.raises(DelegateError) as exc_info:
            await policy.admit()
        assert exc_info.value.code is ErrorCode.QUOTA_EXHAUSTED

        clock.advance(200.0)
        assert await policy.admit() == 30.0

        await policy.record_exhausted(None, "unknown reset")
        clock.advance(599.0)
        with pytest.raises(DelegateError) as exc_info:
            await policy.admit()
        assert exc_info.value.code is ErrorCode.QUOTA_EXHAUSTED
        clock.advance(1.0)
        assert await policy.admit() == 30.0

    asyncio.run(run())


def test_rate_limit_retry_after_and_exponential_backoff_with_reset() -> None:
    async def run() -> None:
        clock = FakeClock(100.0)
        policy = CopilotCreditPolicy(_make_cfg(), "copilot", clock, rng=lambda: 0.5)

        await policy.record_rate_limited(12.0)
        clock.advance(11.0)
        with pytest.raises(DelegateError) as exc_info:
            await policy.admit()
        assert exc_info.value.code is ErrorCode.RATE_LIMITED
        clock.advance(1.0)
        assert await policy.admit() == 30.0

        await policy.record_result(1.0, ok=True)
        for expected_delay in (30.0, 60.0, 120.0, 240.0, 480.0, 900.0, 900.0):
            await policy.record_rate_limited(None)
            assert policy.snapshot().cooldown_until == pytest.approx(clock.now() + expected_delay)
            clock.advance(expected_delay)

        await policy.record_result(2.0, ok=True)
        await policy.record_rate_limited(None)
        assert policy.snapshot().cooldown_until == pytest.approx(clock.now() + 30.0)

        clock_jitter = FakeClock(100.0)
        low_jitter = CopilotCreditPolicy(_make_cfg(), "copilot", clock_jitter, rng=lambda: 0.0)
        await low_jitter.record_rate_limited(None)
        assert low_jitter.snapshot().cooldown_until == pytest.approx(127.0)
        high_jitter = CopilotCreditPolicy(_make_cfg(), "copilot", clock_jitter, rng=lambda: 1.0)
        await high_jitter.record_rate_limited(None)
        assert high_jitter.snapshot().cooldown_until == pytest.approx(133.0)

    asyncio.run(run())


def test_unknown_quota_conservative_and_block_modes() -> None:
    async def run() -> None:
        clock = FakeClock(100.0)
        blocked = CopilotCreditPolicy(_make_cfg(quota_unknown_policy="block"), "copilot", clock)
        with pytest.raises(DelegateError) as exc_info:
            await blocked.admit()
        assert exc_info.value.code is ErrorCode.QUOTA_EXHAUSTED

        conservative = CopilotCreditPolicy(
            _make_cfg(quota_unknown_policy="conservative", unknown_quota_job_cap=2), "copilot", clock
        )
        assert await conservative.admit() == 30.0
        await conservative.record_result(None, ok=True)
        assert await conservative.admit() == 30.0
        with pytest.raises(DelegateError) as exc_info:
            await conservative.admit()
        assert exc_info.value.code is ErrorCode.QUOTA_EXHAUSTED

        await conservative.record_result(5.0, ok=True)
        assert await conservative.admit() == 30.0

    asyncio.run(run())


def test_shared_leaser_propagates_exhausted_state() -> None:
    async def run() -> None:
        clock = FakeClock(500.0)
        leaser = FakeLeaser()
        policy_a = CopilotCreditPolicy(_make_cfg(), "copilot", clock, leaser=leaser)
        policy_b = CopilotCreditPolicy(_make_cfg(), "copilot", clock, leaser=leaser)

        await policy_a.record_exhausted(800.0, "account limit")
        with pytest.raises(DelegateError) as exc_info:
            await policy_b.admit()
        assert exc_info.value.code is ErrorCode.QUOTA_EXHAUSTED

        clock.advance(300.0)
        assert await policy_b.admit() == 30.0

    asyncio.run(run())


def test_concurrent_admit_never_exceeds_unknown_quota_job_cap() -> None:
    async def run() -> None:
        clock = FakeClock(100.0)
        leaser = FakeLeaser(yield_on_get=True)
        policy = CopilotCreditPolicy(
            _make_cfg(quota_unknown_policy="conservative", unknown_quota_job_cap=4),
            "copilot",
            clock,
            leaser=leaser,
        )
        results = await asyncio.gather(*(policy.admit() for _ in range(10)), return_exceptions=True)
        admitted = [r for r in results if isinstance(r, float)]
        rejected = [r for r in results if isinstance(r, DelegateError)]
        assert admitted == [30.0, 30.0, 30.0, 30.0]
        assert len(rejected) == 6
        assert all(err.code is ErrorCode.QUOTA_EXHAUSTED for err in rejected)

    asyncio.run(run())
