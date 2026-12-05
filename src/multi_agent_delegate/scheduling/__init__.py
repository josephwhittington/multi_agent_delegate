"""Scheduling: DAG validation, resource admission and the async scheduler (W3).

See docs/scheduling.md. Imports only ``multi_agent_delegate.contracts``.
"""

from .dag import validate_graph
from .resources import Reservation, ResourcePool, Shortfall
from .scheduler import FAIL_FAST_TRIGGERS, AsyncScheduler

__all__ = ["FAIL_FAST_TRIGGERS", "AsyncScheduler", "Reservation", "ResourcePool", "Shortfall", "validate_graph"]
