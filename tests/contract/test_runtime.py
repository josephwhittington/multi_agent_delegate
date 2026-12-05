from __future__ import annotations

import pytest

from multi_agent_delegate.contracts import CancellationToken, Deadline, DelegateError, ErrorCode
from multi_agent_delegate.contracts.fakes import FakeClock


def test_cancel_is_idempotent_and_runs_callbacks_once() -> None:
    t = CancellationToken()
    calls: list[int] = []
    t.on_cancel(lambda: calls.append(1))
    t.cancel("a")
    t.cancel("b")
    assert t.cancelled
    assert t.reason == "a"
    assert calls == [1]
    t.on_cancel(lambda: calls.append(2))
    assert calls == [1, 2]
    with pytest.raises(DelegateError) as ei:
        t.raise_if_cancelled()
    assert ei.value.code is ErrorCode.CANCELLED


def test_child_token_follows_parent_not_reverse() -> None:
    parent = CancellationToken()
    child = CancellationToken(parent)
    child.cancel()
    assert not parent.cancelled
    child2 = CancellationToken(parent)
    parent.cancel("p")
    assert child2.cancelled
    assert child2.reason == "p"
    assert CancellationToken(parent).cancelled


def test_deadline() -> None:
    clock = FakeClock()
    d = Deadline.after_ms(clock, 1500)
    assert not d.expired
    assert d.remaining_s() == pytest.approx(1.5)
    clock.advance(1.5)
    assert d.expired
    assert d.remaining_s() == 0
    with pytest.raises(DelegateError) as ei:
        d.raise_if_expired()
    assert ei.value.code is ErrorCode.TIMEOUT
