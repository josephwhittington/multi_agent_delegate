"""Optional NVIDIA GPU memory telemetry via NVML (``nvidia-ml-py``, module ``pynvml``).

``pynvml`` is an optional extra (``multi-agent-delegate[nvml]``). It is imported lazily on every probe;
when it is missing, no driver is present, or any NVML call fails, :func:`probe_gpu` returns
``None`` -- callers record ``None`` (unknown), never a fabricated 0.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from multi_agent_delegate.contracts import Clock

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuSnapshot:
    index: int
    name: str
    driver_version: str | None
    used_bytes: int
    total_bytes: int

    @property
    def free_bytes(self) -> int:
        return max(0, self.total_bytes - self.used_bytes)


def _text(v: Any) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes | bytearray) else str(v)


def _load_nvml() -> Any | None:
    try:
        return importlib.import_module("pynvml")
    except ImportError:
        return None


def probe_gpu(index: int = 0) -> GpuSnapshot | None:
    """One synchronous NVML reading for GPU ``index`` or ``None`` if unavailable. Cheap
    (milliseconds) but blocking; wrap in ``asyncio.to_thread`` on hot paths."""
    nvml = _load_nvml()
    if nvml is None:
        return None
    try:
        nvml.nvmlInit()
    except Exception:  # NVMLError_LibraryNotFound, DriverNotLoaded, ...
        log.debug("NVML init failed", exc_info=True)
        return None
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)
        name = _text(nvml.nvmlDeviceGetName(handle))
        try:
            driver: str | None = _text(nvml.nvmlSystemGetDriverVersion())
        except Exception:
            driver = None
        return GpuSnapshot(
            index=index,
            name=name,
            driver_version=driver,
            used_bytes=int(mem.used),
            total_bytes=int(mem.total),
        )
    except Exception:
        log.debug("NVML query failed", exc_info=True)
        return None
    finally:
        with contextlib.suppress(Exception):
            nvml.nvmlShutdown()


GpuProbe = Callable[[], GpuSnapshot | None]


class PeakVramSampler:
    """Async context manager that samples GPU memory every ``interval_s`` (on the injected clock)
    while the body runs and keeps the peak.

    ``peak_used_bytes`` is ``None`` when no sample succeeded (no GPU / no NVML) -- never 0.
    Samples are taken on entry, periodically, and once more on exit. The probe runs inline on the
    event loop (NVML reads take ~1 ms); pass a custom ``probe`` to change that.
    """

    def __init__(self, clock: Clock, *, interval_s: float = 0.25, probe: GpuProbe | None = None) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self._clock = clock
        self._interval = interval_s
        self._probe: GpuProbe = probe if probe is not None else probe_gpu
        self._task: asyncio.Task[None] | None = None
        self.samples = 0
        self.failed_samples = 0
        self.peak_used_bytes: int | None = None
        self.baseline_used_bytes: int | None = None
        self.last: GpuSnapshot | None = None

    @property
    def peak_delta_bytes(self) -> int | None:
        """Peak minus the first successful reading; ``None`` if either is unknown."""
        if self.peak_used_bytes is None or self.baseline_used_bytes is None:
            return None
        return max(0, self.peak_used_bytes - self.baseline_used_bytes)

    def sample(self) -> GpuSnapshot | None:
        try:
            snap = self._probe()
        except Exception:
            log.debug("GPU probe raised", exc_info=True)
            snap = None
        if snap is None:
            self.failed_samples += 1
            return None
        self.samples += 1
        self.last = snap
        if self.baseline_used_bytes is None:
            self.baseline_used_bytes = snap.used_bytes
        if self.peak_used_bytes is None or snap.used_bytes > self.peak_used_bytes:
            self.peak_used_bytes = snap.used_bytes
        return snap

    async def _run(self) -> None:
        while True:
            await self._clock.sleep(self._interval)
            self.sample()

    async def __aenter__(self) -> PeakVramSampler:
        self.sample()
        self._task = asyncio.create_task(self._run(), name="peak-vram-sampler")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.sample()
