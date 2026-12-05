"""Runtime primitives shared by every layer: clock and cancellation.

They live in ``contracts`` because every module needs them and ``contracts`` may not import
anything else. They are deliberately tiny and dependency-free.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from .errors import DelegateError, ErrorCode


@runtime_checkable
class Clock(Protocol):
    """Injected time source. ``monotonic`` is for deadlines and durations, ``now`` (epoch seconds)
    for timestamps that get persisted."""

    def monotonic(self) -> float: ...

    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def now(self) -> float:
        return time.time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


class CancellationToken:
    """Cooperative cancellation shared between scheduler, provider and validator.

    ``cancel`` is idempotent and callable from any coroutine on the loop. Work should call
    ``raise_if_cancelled`` at safe points, or ``await wait()`` to race against it.
    """

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._event = asyncio.Event()
        self._reason: str | None = None
        self._callbacks: list[Callable[[], None]] = []
        if parent is not None:
            if parent.cancelled:
                self.cancel(parent.reason or "parent cancelled")
            else:
                parent.on_cancel(lambda: self.cancel(parent.reason or "parent cancelled"))

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str = "cancelled") -> None:
        if self._event.is_set():
            return
        self._reason = reason
        self._event.set()
        callbacks, self._callbacks = self._callbacks, []
        for cb in callbacks:
            cb()

    def on_cancel(self, cb: Callable[[], None]) -> None:
        """Run ``cb`` once on cancellation (immediately if already cancelled)."""
        if self._event.is_set():
            cb()
        else:
            self._callbacks.append(cb)

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise DelegateError(ErrorCode.CANCELLED, self._reason or "cancelled")

    async def wait(self) -> None:
        await self._event.wait()


class Deadline:
    """Absolute deadline on an injected clock."""

    def __init__(self, clock: Clock, at_monotonic: float) -> None:
        self._clock = clock
        self.at = at_monotonic

    @classmethod
    def after_ms(cls, clock: Clock, timeout_ms: int) -> Deadline:
        return cls(clock, clock.monotonic() + timeout_ms / 1000.0)

    def remaining_s(self) -> float:
        return max(0.0, self.at - self._clock.monotonic())

    @property
    def expired(self) -> bool:
        return self._clock.monotonic() >= self.at

    def raise_if_expired(self) -> None:
        if self.expired:
            raise DelegateError(ErrorCode.TIMEOUT, "deadline exceeded")
