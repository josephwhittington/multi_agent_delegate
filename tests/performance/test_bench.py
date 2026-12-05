"""Benchmark harness tests: percentile math and a full fake matrix (W7)."""

from __future__ import annotations

import asyncio
import csv
import statistics
from pathlib import Path
from typing import Any

import pytest
from evals.report import describe, median, percentile, strip_timestamps
from evals.runners import bench
from evals.runners.bench import BenchSettings, fake_target, is_oom, offload_from_ps, run_bench, write_bench

from multi_agent_delegate.contracts import ErrorCode, ErrorInfo, Status, TaskResult, Timing

# ---------------------------------------------------------------- statistics


def test_percentile_linear_interpolation() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]
    assert percentile(xs, 50) == 2.5
    assert percentile(xs, 95) == pytest.approx(3.85)
    assert percentile(xs, 0) == 1.0
    assert percentile(xs, 100) == 4.0
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0  # order independent
    with pytest.raises(ValueError, match="q must be"):
        percentile(xs, 101)


@pytest.mark.parametrize("xs", [[1.0], [5.0, 1.0], [1.0, 2.0, 10.0, 11.0, 50.0], [float(i) for i in range(1, 22)]])
def test_median_matches_statistics_and_p95_matches_inclusive_quantiles(xs: list[float]) -> None:
    assert median(xs) == pytest.approx(statistics.median(xs))
    if len(xs) > 1:
        assert percentile(xs, 95) == pytest.approx(statistics.quantiles(xs, n=100, method="inclusive")[94])


def test_describe_ignores_none_and_never_fabricates() -> None:
    d = describe([None, None])
    assert d == {"n": 0, "median": None, "p50": None, "p95": None, "min": None, "max": None}
    d2 = describe([1.0, None, 3.0])
    assert d2["n"] == 2
    assert d2["median"] == 2.0
    assert d2["p50"] == 2.0


# ---------------------------------------------------------------- detectors


def test_offload_and_oom_detection() -> None:
    assert offload_from_ps([{"name": "m", "size": 10, "size_vram": 7}], "m") is True
    assert offload_from_ps([{"name": "m", "size": 10, "size_vram": 10}], "m") is False
    assert offload_from_ps([{"name": "other", "size": 10, "size_vram": 1}], "m") is None
    timing = Timing(queue_ms=0, total_ms=0)

    def failed(code: ErrorCode, msg: str) -> TaskResult:
        info = ErrorInfo(code=code, retryable=False, safe_message=msg)
        return TaskResult(task_id="t", status=Status.FAILED, error=info, timing=timing)

    assert is_oom(failed(ErrorCode.RESOURCE_EXHAUSTED, "x"))
    assert is_oom(failed(ErrorCode.PROVIDER_ERROR, "CUDA error: out of memory"))
    assert not is_oom(failed(ErrorCode.TIMEOUT, "timed out"))


# ---------------------------------------------------------------- fake matrix


def _bench(settings: BenchSettings) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        return await run_bench(fake_target(), settings)

    return asyncio.run(go())


FAKE_SETTINGS = BenchSettings(model="fake-small", fake_oom_condition=(4, 4096))


@pytest.fixture(scope="module")
def fake_report() -> dict[str, Any]:
    return _bench(FAKE_SETTINGS)


def test_fake_bench_full_matrix(fake_report: dict[str, Any]) -> None:
    r = fake_report
    assert r["environment"] == "fake"
    assert "FAKE" in r["notice"]
    conds = {(c["mode"], c["context_tokens"], c["concurrency"]) for c in r["conditions"]}
    assert conds == {(m, ctx, c) for m in ("warm", "cold") for ctx in (2048, 4096) for c in (1, 2, 4)}
    for c in r["conditions"]:
        assert c["samples"] == c["concurrency"] * 3  # >= 3 repetitions per condition
        lat = c["latency_ms"]
        assert lat["p50"] == lat["median"]
        assert lat["p95"] >= lat["p50"]
        assert c["peak_vram_mib"] is not None
    assert len(r["samples"]) == sum(c["samples"] for c in r["conditions"])
    assert len(r["waves"]) == 2 * 2 * 3 * 3


def test_fake_bench_metadata(fake_report: dict[str, Any]) -> None:
    md = fake_report["metadata"]
    assert md["ollama_version"] == "fake-ollama-0.0"
    assert md["model"]["digest"]
    assert md["model"]["quantization"] == "fake-q4"
    assert md["gpu"]["driver"] == "fake-0.0"
    assert {"os", "python"} <= set(md["host"])


def test_fake_bench_detects_oom_offload_and_cold_penalty(fake_report: dict[str, Any]) -> None:
    by = {(c["mode"], c["context_tokens"], c["concurrency"]): c for c in fake_report["conditions"]}
    assert by[("warm", 4096, 4)]["oom_count"] == 1
    assert by[("warm", 4096, 4)]["error_codes"] == {"RESOURCE_EXHAUSTED": 1}
    assert by[("warm", 2048, 1)]["oom_count"] == 0
    assert by[("warm", 4096, 4)]["offload_detected"] is True
    assert by[("warm", 2048, 1)]["offload_detected"] is False
    cold, warm = by[("cold", 2048, 1)], by[("warm", 2048, 1)]
    assert cold["prefill_ms"]["median"] > warm["prefill_ms"]["median"]
    samples = [s for s in fake_report["samples"] if not s["success"]]
    assert any(s["error_code"] is None and s["status"] == "needs_escalation" for s in samples)


def test_fake_bench_is_reproducible(fake_report: dict[str, Any]) -> None:
    assert strip_timestamps(_bench(FAKE_SETTINGS)) == strip_timestamps(fake_report)


def test_write_bench_outputs(fake_report: dict[str, Any], tmp_path: Path) -> None:
    paths = write_bench(fake_report, tmp_path)
    assert [p.suffix for p in paths] == [".json", ".csv", ".csv"]
    with paths[1].open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == len(fake_report["samples"])
    with paths[2].open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12
    assert {"latency_p50_ms", "latency_p95_ms", "latency_median_ms"} <= set(rows[0])


def test_sustained_mode_separates_infra_from_quality() -> None:
    r = _bench(BenchSettings(model="fake-small", sustained=50))
    s = r["sustained"]
    assert r["environment"] == "fake"
    assert s["jobs_submitted"] == s["results_returned"] == 50
    assert s["order_preserved"]
    assert s["infrastructure_completed"] == 49
    assert s["infrastructure_completion_rate"] == 0.98
    assert s["error_codes"] == {"OVERLOADED": 1}
    assert s["quality_failures"] >= 1
    assert s["validated_success_rate"] < s["infrastructure_completion_rate"]
    assert s["leaked_permits"] is None
    assert "not observable" in s["leaked_permits_note"]


def test_cli_fake(tmp_path: Path) -> None:
    assert bench.main(["--fake", "--reps", "3", "--out-dir", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("bench-*-fake.json"))) == 1
    with pytest.raises(SystemExit):
        bench.parse_args(["--live"])
