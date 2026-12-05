from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.contracts import DelegateError, ErrorCode, SchedulerSpec
from multi_agent_delegate.contracts.models import ResourceEstimate
from multi_agent_delegate.scheduling import Reservation, ResourcePool, Shortfall


def est(pool: str = "p", vram: int = 0, slots: int = 1) -> ResourceEstimate:
    return ResourceEstimate(pool=pool, vram_bytes=vram, slots=slots)


def spec(slots: int = 2, budget: int | None = None, margin: int = 0) -> SchedulerSpec:
    return SchedulerSpec(global_slots=slots, vram_budget_bytes=budget, vram_margin_bytes=margin)


def test_reserve_release_is_atomic_and_idempotent() -> None:
    pool = ResourcePool(spec(2, budget=100, margin=10))
    assert pool.vram_capacity == 90
    r = pool.try_reserve(est(vram=50))
    assert isinstance(r, Reservation)
    assert (pool.in_use, pool.vram_in_use, pool.pool_in_use("p")) == (1, 50, 1)
    # Does not fit VRAM: nothing at all is reserved.
    assert pool.try_reserve(est(pool="q", vram=41)) is Shortfall.VRAM
    assert (pool.in_use, pool.vram_in_use, pool.pool_in_use("q")) == (1, 50, 0)
    pool.release(r)
    pool.release(r)
    pool.release(None)
    assert (pool.in_use, pool.vram_in_use, pool.live_reservations) == (0, 0, 0)


def test_global_and_pool_shortfalls() -> None:
    pool = ResourcePool(spec(3), {"a": 1})
    assert pool.pool_cap("a") == 1
    assert pool.pool_cap("b") == 3
    a1 = pool.try_reserve(est("a"))
    assert isinstance(a1, Reservation)
    assert pool.try_reserve(est("a")) is Shortfall.POOL
    assert isinstance(pool.try_reserve(est("b")), Reservation)
    assert isinstance(pool.try_reserve(est("b")), Reservation)
    assert pool.try_reserve(est("b")) is Shortfall.GLOBAL


def test_callable_caps_and_clamp() -> None:
    pool = ResourcePool(spec(4), lambda key: 0 if key == "zero" else 2)
    assert pool.pool_cap("zero") == 1
    assert pool.pool_cap("x") == 2


def test_no_budget_means_slots_only() -> None:
    pool = ResourcePool(spec(1))
    assert pool.vram_capacity is None
    r = pool.try_reserve(est(vram=10**15))
    assert isinstance(r, Reservation)
    pool.check_feasible(est(vram=10**15))


def test_margin_larger_than_budget_gives_zero_capacity() -> None:
    pool = ResourcePool(spec(1, budget=10, margin=50))
    assert pool.vram_capacity == 0
    pool.check_feasible(est(vram=0))
    with pytest.raises(DelegateError):
        pool.check_feasible(est(vram=1))


@pytest.mark.parametrize(
    ("e", "caps"),
    [
        (est(slots=3), None),
        (est(pool="a", slots=2), {"a": 1}),
        (est(vram=91), None),
        (est(pool="w", vram=50), None),  # 50 + 41 base > 90
    ],
)
def test_never_fits_is_resource_exhausted(e: ResourceEstimate, caps: dict[str, int] | None) -> None:
    pool = ResourcePool(spec(2, budget=100, margin=10), caps, pool_base_vram={"w": 41})
    with pytest.raises(DelegateError) as ei:
        pool.check_feasible(e)
    assert ei.value.code is ErrorCode.RESOURCE_EXHAUSTED
    assert ei.value.retryable is False


def test_pool_base_vram_charged_once_per_active_pool() -> None:
    pool = ResourcePool(spec(4, budget=10), pool_base_vram=lambda key: 4 if key == "x" else 0)
    rs = [pool.try_reserve(est("x", vram=2)) for _ in range(3)]
    assert all(isinstance(r, Reservation) for r in rs)
    assert pool.vram_in_use == 10
    assert pool.try_reserve(est("x", vram=1)) is Shortfall.VRAM
    for r in rs[:2]:
        assert isinstance(r, Reservation)
        pool.release(r)
    assert pool.vram_in_use == 6  # base still charged while x is active
    last = rs[2]
    assert isinstance(last, Reservation)
    pool.release(last)
    assert pool.vram_in_use == 0


def test_external_overload_shrinks_admission_and_notifies() -> None:
    pool = ResourcePool(spec(3))
    events: list[int] = []
    pool.add_listener(lambda: events.append(pool.effective_global_slots))
    pool.set_external_overload(True)
    assert pool.effective_global_slots == 1
    assert events == []  # shrinking does not wake anyone
    assert isinstance(pool.try_reserve(est()), Reservation)
    assert pool.try_reserve(est()) is Shortfall.GLOBAL
    pool.set_external_overload(True, slot_limit=0)
    assert pool.effective_global_slots == 1
    pool.set_external_overload(True, slot_limit=2)
    assert pool.effective_global_slots == 2
    pool.set_external_overload(False)
    assert pool.effective_global_slots == 3
    assert events == [3]


def test_report_pressure_reduces_available_vram() -> None:
    pool = ResourcePool(spec(4, budget=100))
    woke: list[bool] = []
    pool.add_listener(lambda: woke.append(True))
    pool.report_pressure(external_vram_bytes=70)
    assert pool.external_vram_bytes == 70
    assert woke == []
    assert pool.try_reserve(est(vram=40)) is Shortfall.VRAM
    pool.check_feasible(est(vram=40))  # still feasible on an idle system
    pool.report_pressure(external_vram_bytes=0)
    assert woke == [True]
    assert isinstance(pool.try_reserve(est(vram=40)), Reservation)
    with pytest.raises(DelegateError) as ei:
        pool.report_pressure(external_vram_bytes=-1)
    assert ei.value.code is ErrorCode.INVALID_INPUT


ops = st.lists(
    st.one_of(
        st.tuples(
            st.just("reserve"),
            st.sampled_from(["a", "b", "c"]),
            st.integers(min_value=0, max_value=60),
            st.integers(min_value=1, max_value=2),
        ),
        st.tuples(st.just("release"), st.integers(min_value=0, max_value=50)),
        st.tuples(st.just("double_release"), st.integers(min_value=0, max_value=50)),
        st.tuples(st.just("overload"), st.booleans()),
        st.tuples(st.just("pressure"), st.integers(min_value=0, max_value=80)),
    ),
    max_size=60,
)


@settings(max_examples=200, deadline=None)
@given(ops)
def test_property_permits_never_negative_or_over_caps(seq: list[tuple[object, ...]]) -> None:
    caps = {"a": 1, "b": 2}
    base = {"c": 15}
    pool = ResourcePool(spec(3, budget=110, margin=10), caps, pool_base_vram=base)
    held: list[Reservation] = []
    all_made: list[Reservation] = []
    for op in seq:
        kind = op[0]
        if kind == "reserve":
            _, p, vram, slots = op
            assert isinstance(p, str)
            assert isinstance(vram, int)
            assert isinstance(slots, int)
            try:
                pool.check_feasible(est(p, vram, slots))
            except DelegateError:
                continue
            r = pool.try_reserve(est(p, vram, slots))
            if isinstance(r, Reservation):
                held.append(r)
                all_made.append(r)
        elif kind == "release" and held:
            assert isinstance(op[1], int)
            pool.release(held.pop(op[1] % len(held)))
        elif kind == "double_release" and all_made:
            assert isinstance(op[1], int)
            r = all_made[op[1] % len(all_made)]
            pool.release(r)
            if r in held:
                held.remove(r)
        elif kind == "overload":
            pool.set_external_overload(bool(op[1]))
        elif kind == "pressure":
            assert isinstance(op[1], int)
            pool.report_pressure(external_vram_bytes=op[1])
        # invariants after every step
        assert 0 <= pool.in_use <= pool.global_slots
        assert 0 <= pool.vram_in_use <= 100
        for p in ("a", "b", "c"):
            assert 0 <= pool.pool_in_use(p) <= pool.pool_cap(p)
        assert pool.in_use == sum(r.slots for r in held)
        active = {r.pool for r in held}
        assert pool.vram_in_use == sum(r.vram_bytes for r in held) + sum(base.get(p, 0) for p in active)
    for r in list(held):
        pool.release(r)
    assert (pool.in_use, pool.vram_in_use, pool.live_reservations) == (0, 0, 0)
