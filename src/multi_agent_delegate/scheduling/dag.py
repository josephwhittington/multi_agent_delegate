"""Batch graph validation (spec §3, §6).

``validate_graph`` runs before any job of a batch is admitted. It rejects oversize batches,
duplicate task ids, dependencies on unknown ids and cycles with ``INVALID_INPUT``; messages name
task ids only (ids are pattern-validated, never prompt text).
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import MAX_BATCH_NODES, TaskRequest


def validate_graph(tasks: Sequence[TaskRequest], *, max_nodes: int = MAX_BATCH_NODES) -> list[str]:
    """Return task ids in a topological order (dependencies first).

    Ties are broken by input order: among tasks whose dependencies are all satisfied, the one that
    appears first in ``tasks`` comes first. The result is therefore deterministic.
    """
    if len(tasks) > max_nodes:
        raise DelegateError(ErrorCode.INVALID_INPUT, f"batch has {len(tasks)} tasks; the limit is {max_nodes}")

    index: dict[str, int] = {}
    for i, task in enumerate(tasks):
        if task.task_id in index:
            raise DelegateError(ErrorCode.INVALID_INPUT, f"duplicate task id: {task.task_id}")
        index[task.task_id] = i

    dependents: list[list[int]] = [[] for _ in tasks]
    indegree = [0] * len(tasks)
    for i, task in enumerate(tasks):
        for dep in task.dependency_ids:
            j = index.get(dep)
            if j is None:
                raise DelegateError(ErrorCode.INVALID_INPUT, f"task {task.task_id} depends on unknown task id: {dep}")
            dependents[j].append(i)
            indegree[i] += 1

    ready = [i for i, d in enumerate(indegree) if d == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(tasks[i].task_id)
        for k in dependents[i]:
            indegree[k] -= 1
            if indegree[k] == 0:
                heapq.heappush(ready, k)

    if len(order) != len(tasks):
        raise DelegateError(
            ErrorCode.INVALID_INPUT, f"dependency cycle involving task {_node_on_cycle(tasks, index, indegree)}"
        )
    return order


def _node_on_cycle(tasks: Sequence[TaskRequest], index: dict[str, int], indegree: list[int]) -> str:
    """Name a task that is really on a cycle, not merely downstream of one.

    Every unprocessed node still has an unprocessed dependency, so walking dependencies through
    unprocessed nodes must revisit a node; the first revisited node lies on a cycle.
    """
    current = next(i for i, d in enumerate(indegree) if d > 0)
    seen: set[int] = set()
    while current not in seen:
        seen.add(current)
        current = next(index[d] for d in tasks[current].dependency_ids if indegree[index[d]] > 0)
    return tasks[current].task_id
