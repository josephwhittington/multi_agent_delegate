"""Shared helpers for eval and benchmark reports: percentiles, environment metadata, writers."""

from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from multi_agent_delegate.contracts import DelegateService

from .corpus import EVALS_DIR

REPORTS_DIR = EVALS_DIR / "reports"
FAKE_NOTICE = (
    "FAKE ENVIRONMENT: every number in this report comes from a scripted fake service with "
    "deterministic delays. It is NOT a quality or performance measurement of any model or GPU."
)
#: Keys that legitimately differ between two otherwise identical runs.
TIMESTAMP_KEYS = frozenset({"generated_at", "date", "wall_clock_s", "output_files"})


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (the 'inclusive' / numpy-default method). ``q`` in
    [0, 100]. Empty input → None (never a fabricated zero)."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def median(values: Sequence[float]) -> float | None:
    return percentile(values, 50)


def describe(values: Iterable[float | None]) -> dict[str, float | int | None]:
    xs = [float(v) for v in values if v is not None]
    return {
        "n": len(xs),
        "median": _r(median(xs)),
        "p50": _r(percentile(xs, 50)),
        "p95": _r(percentile(xs, 95)),
        "min": _r(min(xs)) if xs else None,
        "max": _r(max(xs)) if xs else None,
    }


def _r(v: float | None, nd: int = 3) -> float | None:
    return None if v is None else round(v, nd)


def git_info(cwd: Path = EVALS_DIR) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    sha = run("rev-parse", "HEAD")
    return {"sha": sha, "branch": run("rev-parse", "--abbrev-ref", "HEAD")}


def host_info() -> dict[str, Any]:
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "executable_is_venv": sys.prefix != sys.base_prefix,
    }


async def service_info(service: DelegateService) -> dict[str, Any]:
    models = await service.list_models()
    health = await service.health()
    return {
        "models": [
            {
                "provider_id": m.provider_id,
                "model_id": m.model_id,
                "digest": m.digest,
                "quantization": m.quantization,
                "rank": m.rank,
                "remote": m.remote,
                "max_context_tokens": m.capabilities.max_context_tokens,
            }
            for m in models
        ],
        "providers": [
            {
                "provider_id": h.provider_id,
                "healthy": h.healthy,
                "version": h.version,
                "detail": h.detail[:200],
                "loaded_models": list(h.loaded_models),
            }
            for h in health
        ],
    }


def utc_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def utc_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).isoformat(timespec="seconds")


def strip_timestamps(obj: Any) -> Any:
    """Copy of a report without fields that legitimately vary between identical runs."""
    if isinstance(obj, Mapping):
        return {k: strip_timestamps(v) for k, v in obj.items() if k not in TIMESTAMP_KEYS}
    if isinstance(obj, list):
        return [strip_timestamps(v) for v in obj]
    return obj


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: _csv_value(row.get(k)) for k in columns})


def _csv_value(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, list | tuple | dict):
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    return v
