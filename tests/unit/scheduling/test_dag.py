from __future__ import annotations

import graphlib

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import MAX_BATCH_NODES
from multi_agent_delegate.scheduling import validate_graph

from .conftest import req


def test_topological_order_with_input_order_tiebreak() -> None:
    tasks = [req("c", ("a", "b")), req("b"), req("a"), req("d", ("c",)), req("e")]
    # Among ready tasks the lowest input index wins: c (index 0) becomes ready before e (index 4).
    assert validate_graph(tasks) == ["b", "a", "c", "d", "e"]


def test_empty_graph() -> None:
    assert validate_graph([]) == []


def test_duplicate_id_rejected() -> None:
    with pytest.raises(DelegateError) as ei:
        validate_graph([req("a"), req("b"), req("a")])
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert "duplicate task id: a" in ei.value.safe_message


def test_missing_dependency_rejected() -> None:
    with pytest.raises(DelegateError) as ei:
        validate_graph([req("a", ("ghost",))])
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert "ghost" in ei.value.safe_message


def test_cycle_names_node_on_cycle_not_downstream() -> None:
    # x -> y -> z -> x is the cycle; w depends on z and is merely downstream; s is fine.
    tasks = [req("w", ("z",)), req("s"), req("x", ("z",)), req("y", ("x",)), req("z", ("y",))]
    with pytest.raises(DelegateError) as ei:
        validate_graph(tasks)
    assert ei.value.code is ErrorCode.INVALID_INPUT
    msg = ei.value.safe_message
    assert "cycle" in msg
    named = msg.rsplit(" ", 1)[-1]
    assert named in {"x", "y", "z"}
    assert "do it" not in msg  # never prompt text


def test_too_many_nodes_rejected() -> None:
    tasks = [req(f"t{i}") for i in range(MAX_BATCH_NODES + 1)]
    with pytest.raises(DelegateError) as ei:
        validate_graph(tasks)
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert validate_graph(tasks[:MAX_BATCH_NODES]) == [t.task_id for t in tasks[:MAX_BATCH_NODES]]


@st.composite
def graphs(draw: st.DrawFn) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    n = draw(st.integers(min_value=1, max_value=12))
    ids = [f"n{i}" for i in range(n)]
    universe = [*ids, "missing"]
    deps: dict[str, tuple[str, ...]] = {}
    for node in ids:
        chosen = draw(st.lists(st.sampled_from(universe), unique=True, max_size=3))
        deps[node] = tuple(d for d in chosen if d != node)
    order = draw(st.permutations(ids))
    return list(order), deps


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(graphs())
def test_property_accepts_iff_acyclic_and_complete(g: tuple[list[str], dict[str, tuple[str, ...]]]) -> None:
    order, deps = g
    tasks = [req(t, deps[t]) for t in order]
    complete = all(d in deps for ds in deps.values() for d in ds)
    acyclic = True
    if complete:
        try:
            graphlib.TopologicalSorter(deps).prepare()
        except graphlib.CycleError:
            acyclic = False
    if not (complete and acyclic):
        with pytest.raises(DelegateError) as ei:
            validate_graph(tasks)
        assert ei.value.code is ErrorCode.INVALID_INPUT
        return
    result = validate_graph(tasks)
    assert sorted(result) == sorted(order)
    pos = {t: i for i, t in enumerate(result)}
    for t, ds in deps.items():
        for d in ds:
            assert pos[d] < pos[t]
