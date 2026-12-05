"""Deterministic percentile method and null-preserving aggregation."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.storage import METRIC_COLUMNS, SqliteStore, percentile, resolve_db_path
from multi_agent_delegate.storage.sqlite_store import _csv_cell, is_unresolved_digest


def test_percentile_edges() -> None:
    assert percentile([], 50) is None
    assert percentile([7.0], 95) == 7.0
    assert percentile([1.0, 2.0], 50) == 1.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0) == 1.0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(min_value=0, max_value=1e7, allow_nan=False), min_size=2, max_size=60))
def test_percentile_matches_inclusive_quantiles(values: list[float]) -> None:
    s = sorted(values)
    q = statistics.quantiles(s, n=100, method="inclusive")
    assert percentile(s, 50) == pytest.approx(q[49], rel=1e-9, abs=1e-6)
    assert percentile(s, 95) == pytest.approx(q[94], rel=1e-9, abs=1e-6)


def _row(**over: object) -> dict[str, object]:
    base: dict[str, object] = dict.fromkeys(METRIC_COLUMNS)
    base.update(
        job_id="j",
        task_type="summarize",
        status="succeeded",
        retries=0,
        escalated=False,
        cache_hit=False,
        validation_failed=False,
        recorded_at=1.0,
    )
    base.update(over)
    return base


def test_summarize_empty_is_all_none() -> None:
    s = SqliteStore.summarize([])
    assert s.jobs == 0
    assert (s.p50_total_ms, s.mean_tokens_per_s, s.input_tokens, s.output_tokens) == (None, None, None, None)


def test_summarize_never_fabricates_zero() -> None:
    s = SqliteStore.summarize([_row(), _row(status="failed")])
    assert s.input_tokens is None
    assert s.output_tokens is None
    assert s.p95_total_ms is None
    assert s.failed == 1
    assert s.estimated_claude_tokens_avoided is None
    assert "estimate" in s.note


def test_unresolved_digest_detection() -> None:
    assert is_unresolved_digest("")
    assert is_unresolved_digest(" Unknown ")
    assert not is_unresolved_digest("sha256:abc")


def test_csv_cell() -> None:
    assert _csv_cell(None) == ""
    assert _csv_cell(True) == "true"
    assert _csv_cell(False) == "false"
    assert _csv_cell(-1.5) == "-1.5"
    assert _csv_cell("+cmd") == "'+cmd"
    assert _csv_cell("ok") == "ok"


def test_resolve_db_path(tmp_path: Path) -> None:
    assert resolve_db_path("a/b.sqlite", tmp_path) == tmp_path / "a" / "b.sqlite"
    absolute = tmp_path / "x.sqlite"
    assert resolve_db_path(str(absolute), Path("elsewhere")) == absolute
    assert resolve_db_path("~/ld.sqlite", tmp_path) == Path.home() / "ld.sqlite"
