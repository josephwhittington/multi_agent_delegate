"""Optional NVML probe and the peak-VRAM sampler (no real GPU needed)."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from multi_agent_delegate.contracts.fakes import FakeClock
from multi_agent_delegate.storage import GpuSnapshot, PeakVramSampler, probe_gpu


class _NvmlError(Exception):
    pass


def _fake_nvml(
    *, init_fails: bool = False, query_fails: bool = False, driver_fails: bool = False
) -> tuple[SimpleNamespace, dict[str, int]]:
    calls = {"init": 0, "shutdown": 0}

    def init() -> None:
        calls["init"] += 1
        if init_fails:
            raise _NvmlError("driver not loaded")

    def shutdown() -> None:
        calls["shutdown"] += 1

    def handle(i: int) -> str:
        if query_fails:
            raise _NvmlError("bad index")
        return f"h{i}"

    def driver() -> str:
        if driver_fails:
            raise _NvmlError("no driver")
        return "566.36"

    mod = SimpleNamespace(
        nvmlInit=init,
        nvmlShutdown=shutdown,
        nvmlDeviceGetHandleByIndex=handle,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=3 * 2**30, total=8 * 2**30, free=5 * 2**30),
        nvmlDeviceGetName=lambda h: b"NVIDIA GeForce RTX 3070 Ti",
        nvmlSystemGetDriverVersion=driver,
    )
    return mod, calls


def test_probe_returns_none_when_pynvml_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes ``import pynvml`` raise ImportError
    assert probe_gpu() is None


def test_probe_reads_fake_nvml(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, calls = _fake_nvml()
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    snap = probe_gpu()
    assert snap == GpuSnapshot(
        index=0, name="NVIDIA GeForce RTX 3070 Ti", driver_version="566.36", used_bytes=3 * 2**30, total_bytes=8 * 2**30
    )
    assert snap.free_bytes == 5 * 2**30
    assert calls == {"init": 1, "shutdown": 1}


def test_probe_driver_version_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, _ = _fake_nvml(driver_fails=True)
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    snap = probe_gpu()
    assert snap is not None
    assert snap.driver_version is None


@pytest.mark.parametrize(("init_fails", "query_fails", "shutdowns"), [(True, False, 0), (False, True, 1)])
def test_probe_nvml_errors_return_none(
    monkeypatch: pytest.MonkeyPatch, init_fails: bool, query_fails: bool, shutdowns: int
) -> None:
    mod, calls = _fake_nvml(init_fails=init_fails, query_fails=query_fails)
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    assert probe_gpu() is None
    assert calls["shutdown"] == shutdowns


def _snap(used: int) -> GpuSnapshot:
    return GpuSnapshot(index=0, name="gpu", driver_version=None, used_bytes=used, total_bytes=100)


def _scripted(values: list[Any]) -> Iterator[Any]:
    yield from values
    while True:
        yield values[-1]


async def _tick(clock: FakeClock, seconds: float) -> None:
    clock.advance(seconds)
    for _ in range(5):
        await asyncio.sleep(0)


async def test_sampler_tracks_peak(manual_clock: FakeClock) -> None:
    it = _scripted([_snap(10), _snap(40), None, _snap(70), _snap(20)])
    sampler = PeakVramSampler(manual_clock, interval_s=0.5, probe=lambda: next(it))
    async with sampler:
        await _tick(manual_clock, 0)  # let the sampler task start sleeping
        for _ in range(4):
            await _tick(manual_clock, 0.5)
    assert sampler.baseline_used_bytes == 10
    assert sampler.peak_used_bytes == 70
    assert sampler.peak_delta_bytes == 60
    assert sampler.failed_samples == 1
    assert sampler.samples == 5
    assert sampler.last == _snap(20)


async def test_sampler_unknown_stays_none(manual_clock: FakeClock) -> None:
    def boom() -> GpuSnapshot | None:
        raise RuntimeError("probe crashed")

    async with PeakVramSampler(manual_clock, interval_s=1, probe=boom) as s:
        await _tick(manual_clock, 1)
    assert s.peak_used_bytes is None
    assert s.peak_delta_bytes is None
    assert s.samples == 0
    assert s.failed_samples >= 2


async def test_sampler_default_probe_without_nvml(monkeypatch: pytest.MonkeyPatch, manual_clock: FakeClock) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    async with PeakVramSampler(manual_clock) as s:
        pass
    assert s.peak_used_bytes is None


def test_sampler_rejects_bad_interval(clock: FakeClock) -> None:
    with pytest.raises(ValueError, match="interval_s"):
        PeakVramSampler(clock, interval_s=0)
