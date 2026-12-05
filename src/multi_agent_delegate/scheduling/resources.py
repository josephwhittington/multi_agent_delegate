"""Admission resources: global slots, per-pool slot caps and one shared VRAM budget (spec §5, §6).

All methods are synchronous and therefore atomic with respect to the asyncio event loop: there is
no ``await`` between checking and committing a reservation, so no lock is needed (and none is ever
held while inference runs).

VRAM model
    * ``capacity = vram_budget_bytes - vram_margin_bytes`` (``None`` budget = unknown hardware,
      slots only).
    * Each reservation charges its ``ResourceEstimate.vram_bytes`` (per-request KV/scratch).
    * Optionally a *pool base* cost (model weights) is charged once while any job of that pool
      holds a reservation, and released when the pool becomes idle. Weights are shared by
      concurrent requests to the same model, so they must not be summed per job.
    * External pressure (VRAM used by other processes) reduces what is available for new
      admissions but never makes a request "infeasible".
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from multi_agent_delegate.contracts import DelegateError, ErrorCode, SchedulerSpec
from multi_agent_delegate.contracts.models import ResourceEstimate

PoolCaps = Callable[[str], int] | Mapping[str, int]
PoolBaseVram = Callable[[str], int] | Mapping[str, int]


class Shortfall(StrEnum):
    """Why a reservation could not be made right now."""

    POOL = "pool"
    """The job's own pool is at its slot cap. Jobs of other pools are unaffected."""
    GLOBAL = "global"
    """Global slots (possibly reduced by external overload) are exhausted."""
    VRAM = "vram"
    """The shared VRAM budget cannot hold the job right now."""


@dataclass(eq=False)
class Reservation:
    """A held permit. Release it through ``ResourcePool.release`` (idempotent)."""

    id: int
    pool: str
    slots: int
    vram_bytes: int
    released: bool = field(default=False)


def _lookup(source: Callable[[str], int] | Mapping[str, int] | None, key: str) -> int | None:
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(key)
    return source(key)


class ResourcePool:
    def __init__(
        self,
        spec: SchedulerSpec,
        pool_caps: PoolCaps | None = None,
        *,
        pool_base_vram: PoolBaseVram | None = None,
    ) -> None:
        self._global_slots = spec.global_slots
        self._capacity: int | None = (
            None if spec.vram_budget_bytes is None else max(0, spec.vram_budget_bytes - spec.vram_margin_bytes)
        )
        self._pool_caps = pool_caps
        self._pool_base = pool_base_vram
        self._in_use = 0
        self._vram_in_use = 0
        self._pool_slots: dict[str, int] = {}
        self._pool_base_charged: dict[str, int] = {}
        self._external_vram = 0
        self._overload_limit: int | None = None
        self._ids = itertools.count(1)
        self._live: dict[int, Reservation] = {}
        self._listeners: list[Callable[[], None]] = []

    # ------------------------------------------------------------------ introspection

    @property
    def global_slots(self) -> int:
        return self._global_slots

    @property
    def effective_global_slots(self) -> int:
        """Global slots after external-overload reduction (never below 1)."""
        if self._overload_limit is None:
            return self._global_slots
        return max(1, min(self._global_slots, self._overload_limit))

    @property
    def vram_capacity(self) -> int | None:
        return self._capacity

    @property
    def in_use(self) -> int:
        """Global slots currently reserved."""
        return self._in_use

    @property
    def vram_in_use(self) -> int:
        """Bytes currently reserved, including charged pool base costs."""
        return self._vram_in_use

    @property
    def external_vram_bytes(self) -> int:
        return self._external_vram

    @property
    def live_reservations(self) -> int:
        return len(self._live)

    def pool_in_use(self, pool: str) -> int:
        return self._pool_slots.get(pool, 0)

    def pool_cap(self, pool: str) -> int:
        cap = _lookup(self._pool_caps, pool)
        return self._global_slots if cap is None else max(1, cap)

    def pool_base_vram(self, pool: str) -> int:
        base = _lookup(self._pool_base, pool)
        return 0 if base is None else max(0, base)

    # ------------------------------------------------------------------ pressure hooks

    def add_listener(self, cb: Callable[[], None]) -> None:
        """``cb`` runs (synchronously) whenever capacity may have grown."""
        self._listeners.append(cb)

    def report_pressure(self, *, external_vram_bytes: int) -> None:
        """Record VRAM measured in use by *other* processes (e.g. another Ollama client).

        It is subtracted from the budget for new admissions only; running jobs are never
        preempted. Report 0 when the pressure goes away.
        """
        if external_vram_bytes < 0:
            raise DelegateError(ErrorCode.INVALID_INPUT, "external_vram_bytes must be >= 0")
        shrinking = external_vram_bytes > self._external_vram
        self._external_vram = external_vram_bytes
        if not shrinking:
            self._notify()

    def set_external_overload(self, active: bool, *, slot_limit: int = 1) -> None:
        """Shrink admission while the provider reports OVERLOADED (429/503).

        While active, at most ``max(1, slot_limit)`` global slots are admitted. Running jobs are not
        preempted. Call with ``active=False`` to restore the configured limit.
        """
        self._overload_limit = max(1, slot_limit) if active else None
        if not active:
            self._notify()

    def _notify(self) -> None:
        for cb in list(self._listeners):
            cb()

    # ------------------------------------------------------------------ admission

    def check_feasible(self, est: ResourceEstimate) -> None:
        """Raise RESOURCE_EXHAUSTED if ``est`` could never be admitted, even on an idle system."""
        if est.slots > self._global_slots:
            raise DelegateError(
                ErrorCode.RESOURCE_EXHAUSTED,
                f"task needs {est.slots} slots; the global limit is {self._global_slots}",
                retryable=False,
            )
        cap = self.pool_cap(est.pool)
        if est.slots > cap:
            raise DelegateError(
                ErrorCode.RESOURCE_EXHAUSTED,
                f"task needs {est.slots} slots; its pool allows {cap}",
                retryable=False,
            )
        if self._capacity is not None:
            need = est.vram_bytes + self.pool_base_vram(est.pool)
            if need > self._capacity:
                raise DelegateError(
                    ErrorCode.RESOURCE_EXHAUSTED,
                    f"task needs {need} bytes of VRAM; the admission budget is {self._capacity}",
                    retryable=False,
                )

    def shortfall(self, est: ResourceEstimate) -> Shortfall | None:
        """What prevents admitting ``est`` right now (``None`` = it fits)."""
        if self.pool_in_use(est.pool) + est.slots > self.pool_cap(est.pool):
            return Shortfall.POOL
        if self._in_use + est.slots > self.effective_global_slots:
            return Shortfall.GLOBAL
        if self._capacity is not None:
            base = 0 if self.pool_in_use(est.pool) > 0 else self.pool_base_vram(est.pool)
            available = self._capacity - self._external_vram - self._vram_in_use
            if est.vram_bytes + base > available:
                return Shortfall.VRAM
        return None

    def try_reserve(self, est: ResourceEstimate) -> Reservation | Shortfall:
        """Atomically reserve slots, pool slots and VRAM, or nothing at all."""
        reason = self.shortfall(est)
        if reason is not None:
            return reason
        if self.pool_in_use(est.pool) == 0:
            base = self.pool_base_vram(est.pool)
            if base:
                self._pool_base_charged[est.pool] = base
                self._vram_in_use += base
        self._in_use += est.slots
        self._vram_in_use += est.vram_bytes
        self._pool_slots[est.pool] = self.pool_in_use(est.pool) + est.slots
        res = Reservation(next(self._ids), est.pool, est.slots, est.vram_bytes)
        self._live[res.id] = res
        return res

    def release(self, res: Reservation | None) -> None:
        """Return a reservation. Releasing twice (or ``None``) is a no-op.

        Listeners are *not* notified: the caller owns the reservation and re-dispatches itself.
        """
        if res is None or res.released or self._live.pop(res.id, None) is None:
            return
        res.released = True
        self._in_use -= res.slots
        self._vram_in_use -= res.vram_bytes
        left = self._pool_slots[res.pool] - res.slots
        if left:
            self._pool_slots[res.pool] = left
        else:
            del self._pool_slots[res.pool]
            self._vram_in_use -= self._pool_base_charged.pop(res.pool, 0)
        if self._in_use < 0 or self._vram_in_use < 0:  # pragma: no cover - invariant guard
            raise RuntimeError("resource accounting went negative")
