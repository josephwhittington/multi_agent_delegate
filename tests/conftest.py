"""Shared fixtures (integrator-owned). Streams add private fixtures in their own test folders."""

from __future__ import annotations

import pytest

from multi_agent_delegate.contracts.fakes import (
    FakeClock,
    FakeContextBuilder,
    FakeProvider,
    FakeStore,
    FakeValidator,
)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def manual_clock() -> FakeClock:
    return FakeClock(auto_advance=False)


@pytest.fixture
def fake_provider(clock: FakeClock) -> FakeProvider:
    return FakeProvider(clock)


@pytest.fixture
def fake_context() -> FakeContextBuilder:
    return FakeContextBuilder({"ws": {"src/app.py": "def add(a, b):\n    return a + b\n", "README.md": "# demo\n"}})


@pytest.fixture
def fake_validator() -> FakeValidator:
    return FakeValidator()


@pytest.fixture
def fake_store() -> FakeStore:
    return FakeStore()
