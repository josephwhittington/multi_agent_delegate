"""G4 benchmark: concurrency x context x repetitions, warm vs cold, plus a sustained batch mode.

Fake (offline, deterministic; proves the pipeline, measures nothing)::

    uv run python -m evals.runners.bench --fake

Live (needs build_service, a running Ollama and the target GPU)::

    uv run python -m evals.runners.bench --live --config PATH --model qwen3.5:4b-q4_K_M
    uv run python -m evals.runners.bench --live --config PATH --model qwen3.5:4b-q4_K_M --sustained 50

Per sample: latency, prefill/generation ms, tokens/s, success, validated success, error code, OOM.
Per wave: peak VRAM (nvidia-smi or pynvml polling) and offload (Ollama ``/api/ps``: size_vram <
size). Cold = the model was unloaded with ``keep_alive: 0`` just before the wave (live only; the
fake simulates a load delay).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from multi_agent_delegate.contracts import (
    BatchMetrics,
    BatchRequest,
    BatchResult,
    CancellationToken,
    ChatMessage,
    Clock,
    DelegateError,
    DelegateService,
    ErrorCode,
    InferenceRequest,
    JobSnapshot,
    MetricsQuery,
    MetricsSummary,
    ModelProfile,
    ProviderHealth,
    Status,
    SummaryOutput,
    SystemClock,
    TaskRequest,
    TaskResult,
    Timing,
    ValidationCheck,
    ValidationReport,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider, FakeReply

from ..corpus import load_corpus
from ..fake_service import FAKE_MODELS, bucket
from ..report import (
    FAKE_NOTICE,
    REPORTS_DIR,
    describe,
    git_info,
    host_info,
    utc_iso,
    utc_stamp,
    write_csv,
    write_json,
)
from .run import build_request, load_config, with_eval_workspaces

REPORT_SCHEMA = "multi_agent_delegate.evals.bench/1"
DEFAULT_CONCURRENCY = (1, 2, 4)
DEFAULT_CONTEXTS = (2048, 4096)
DEFAULT_REPS = 3
DEFAULT_CASE = "sum-release-notes"
#: Error codes that mean the *model's output* was bad, not the infrastructure.
QUALITY_ERROR_CODES = frozenset({ErrorCode.BAD_OUTPUT.value, ErrorCode.VALIDATION_FAILED.value})
_OOM_MARKERS = ("out of memory", "cuda error", "oom")
SAMPLE_COLUMNS = (
    "mode",
    "context_tokens",
    "concurrency",
    "rep",
    "index",
    "latency_ms",
    "service_total_ms",
    "prefill_ms",
    "generation_ms",
    "input_tokens",
    "output_tokens",
    "tokens_per_s",
    "success",
    "validated_success",
    "status",
    "error_code",
    "oom",
    "wave_peak_vram_mib",
    "wave_offload",
)


# ---------------------------------------------------------------- probes


class GpuMonitor(Protocol):
    async def start(self) -> None: ...

    async def stop(self) -> float | None:
        """Peak used VRAM in MiB since ``start`` (None if unavailable)."""
        ...

    def info(self) -> dict[str, Any]: ...


class ModelProbe(Protocol):
    async def version(self) -> str | None: ...

    async def loaded(self) -> list[dict[str, Any]]:
        """Ollama /api/ps ``models`` entries."""
        ...

    async def details(self, model: str) -> dict[str, Any]: ...

    async def unload(self, model: str) -> bool: ...

    async def aclose(self) -> None: ...


def offload_from_ps(entries: Sequence[dict[str, Any]], model: str) -> bool | None:
    """True if Ollama reports the model partially on CPU (size_vram < size)."""
    for e in entries:
        if model in (e.get("name"), e.get("model")):
            size, vram = e.get("size"), e.get("size_vram")
            if isinstance(size, int) and isinstance(vram, int):
                return vram < size
    return None


class NvidiaSmiMonitor:
    """Polls used VRAM via pynvml when importable, else ``nvidia-smi``. Never raises."""

    def __init__(self, interval_s: float = 0.25, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self._task: asyncio.Task[None] | None = None
        self._peak: float | None = None
        self._nvml: Any = None
        try:
            nvml = importlib.import_module("pynvml")
            nvml.nvmlInit()
            self._nvml = nvml
        except Exception:
            self._nvml = None

    def _sample(self) -> float | None:
        if self._nvml is not None:
            try:
                h = self._nvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
                return float(self._nvml.nvmlDeviceGetMemoryInfo(h).used) / (1024 * 1024)
            except Exception:
                return None
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return None
        try:
            p = subprocess.run(
                [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return float(p.stdout.strip().splitlines()[self.gpu_index])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    async def _loop(self) -> None:
        while True:
            v = await asyncio.to_thread(self._sample)
            if v is not None:
                self._peak = v if self._peak is None else max(self._peak, v)
            await asyncio.sleep(self.interval_s)

    async def start(self) -> None:
        self._peak = None
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> float | None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        last = await asyncio.to_thread(self._sample)
        if last is not None:
            self._peak = last if self._peak is None else max(self._peak, last)
        return self._peak

    def info(self) -> dict[str, Any]:
        exe = shutil.which("nvidia-smi")
        out: dict[str, Any] = {"source": "pynvml" if self._nvml is not None else ("nvidia-smi" if exe else None)}
        if exe:
            try:
                p = subprocess.run(
                    [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                name, driver, total = (x.strip() for x in p.stdout.strip().splitlines()[self.gpu_index].split(","))
                out.update(gpu=name, driver=driver, memory_total_mib=float(total))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                out["error"] = "nvidia-smi query failed"
        return out


class OllamaProbe:
    """Direct Ollama HTTP probe for benchmark metadata and cold starts (live only)."""

    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        import httpx

        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout_s)

    async def version(self) -> str | None:
        r = await self._client.get("/api/version")
        return str(r.json().get("version")) if r.status_code == 200 else None

    async def loaded(self) -> list[dict[str, Any]]:
        r = await self._client.get("/api/ps")
        models = r.json().get("models", []) if r.status_code == 200 else []
        return [m for m in models if isinstance(m, dict)]

    async def details(self, model: str) -> dict[str, Any]:
        r = await self._client.post("/api/show", json={"model": model})
        if r.status_code != 200:
            return {}
        d = r.json().get("details", {})
        return {"quantization": d.get("quantization_level"), "parameter_size": d.get("parameter_size")}

    async def unload(self, model: str) -> bool:
        """``keep_alive: 0`` unload, then wait (bounded) until /api/ps no longer lists it."""
        await self._client.post("/api/generate", json={"model": model, "keep_alive": 0})
        for _ in range(40):
            if offload_from_ps(await self.loaded(), model) is None:
                return True
            await asyncio.sleep(0.25)
        return False

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------- fake target


@dataclass
class FakeGpu:
    """Deterministic VRAM numbers derived from the current fake load."""

    service: FakeBenchService

    async def start(self) -> None:
        self.service.peak_slots = 0

    async def stop(self) -> float | None:
        s = self.service
        return 3300.0 + s.peak_slots * s.last_context / 2048 * 180.0

    def info(self) -> dict[str, Any]:
        return {"source": "fake", "gpu": "FAKE-GPU", "driver": "fake-0.0", "memory_total_mib": 8192.0}


@dataclass
class FakeProbe:
    service: FakeBenchService
    loaded_models: set[str] = field(default_factory=set)

    async def version(self) -> str | None:
        return "fake-ollama-0.0"

    async def loaded(self) -> list[dict[str, Any]]:
        s = self.service
        offload = s.last_context >= 4096 and s.peak_slots >= 4
        size = 4_000_000_000
        return [
            {"name": m, "model": m, "size": size, "size_vram": size - (500_000_000 if offload else 0)}
            for m in sorted(self.loaded_models)
        ]

    async def details(self, model: str) -> dict[str, Any]:
        return {"quantization": "fake-q4", "parameter_size": "fake"}

    async def unload(self, model: str) -> bool:
        self.loaded_models.discard(model)
        self.service.cold.add(model)
        return True

    async def aclose(self) -> None:
        return None


class FakeBenchService:
    """A DelegateService whose timings come from ``FakeProvider`` delays on a ``FakeClock``.

    Deterministic behaviour (for testing the pipeline only): prefill grows with context and
    concurrency, generation slows with concurrency, a cold model adds a load delay, one sample of
    the c=4/4K condition reports OOM, and some outputs fail validation."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.provider = FakeProvider(clock, models=FAKE_MODELS)
        self.cold: set[str] = set()
        self.active = 0
        self.peak_slots = 0
        self.last_context = 2048
        self.probe = FakeProbe(self)

    async def execute(self, request: TaskRequest) -> TaskResult:
        model = request.model_hint or FAKE_MODELS[0].model_id
        meta = request.metadata
        c = int(meta.get("bench_concurrency", "1"))
        self.active += 1
        self.peak_slots = max(self.peak_slots, self.active)
        self.last_context = request.context_tokens
        try:
            if meta.get("bench_oom") == "1":
                raise DelegateError(ErrorCode.RESOURCE_EXHAUSTED, "fake: CUDA error: out of memory")
            load_ms = 1800.0 if model in self.cold else 0.0
            self.cold.discard(model)
            self.probe.loaded_models.add(model)
            out_tokens = 120 + bucket("tok", request.task_id) % 40
            prefill = request.context_tokens / 2048 * 150.0 * (1 + 0.25 * (c - 1)) + load_ms
            gen = out_tokens / (40.0 / (1 + 0.35 * (c - 1))) * 1000
            self.provider.default = FakeReply(
                text="{}",
                delay_s=(prefill + gen) / 1000,
                input_tokens=request.context_tokens // 2,
                output_tokens=out_tokens,
                prefill_ms=round(prefill, 1),
                generation_ms=round(gen, 1),
            )
            t0 = self.clock.monotonic()
            resp = await self.provider.generate(
                InferenceRequest(
                    model_id=model,
                    messages=(ChatMessage(role="user", content=request.prompt),),
                    context_tokens=request.context_tokens,
                    max_output_tokens=request.max_output_tokens,
                    correlation_id=request.task_id,
                ),
                CancellationToken(),
            )
            total = (self.clock.monotonic() - t0) * 1000
            valid = bucket("valid", request.task_id) >= 10
            if not valid:
                return TaskResult(
                    task_id=request.task_id,
                    status=Status.NEEDS_ESCALATION,
                    escalation_reason="fake: validation failed",
                    model_id=model,
                    usage=resp.usage,
                    timing=Timing(
                        queue_ms=0, prefill_ms=resp.prefill_ms, generation_ms=resp.generation_ms, total_ms=total
                    ),
                    validation=(ValidationReport(passed=False, checks=(ValidationCheck(name="fake", passed=False),)),),
                )
            return TaskResult(
                task_id=request.task_id,
                status=Status.SUCCEEDED,
                model_id=model,
                model_digest=resp.model_digest,
                output=SummaryOutput(summary="fake"),
                usage=resp.usage,
                timing=Timing(queue_ms=0, prefill_ms=resp.prefill_ms, generation_ms=resp.generation_ms, total_ms=total),
                validation=(ValidationReport(passed=True, checks=(ValidationCheck(name="fake", passed=True),)),),
            )
        except DelegateError as e:
            status = Status.FAILED
            return TaskResult(
                task_id=request.task_id, status=status, error=e.to_info(), timing=Timing(queue_ms=0, total_ms=0)
            )
        finally:
            self.active -= 1

    async def execute_batch(self, batch: BatchRequest) -> BatchResult:
        results = []
        for i, t in enumerate(batch.tasks):
            if i % 50 == 17:
                err = DelegateError(ErrorCode.OVERLOADED, "fake: provider overloaded")
                results.append(
                    TaskResult(
                        task_id=t.task_id,
                        status=Status.FAILED,
                        error=err.to_info(),
                        timing=Timing(queue_ms=0, total_ms=0),
                    )
                )
            else:
                results.append(await self.execute(t))
        by: dict[Status, int] = dict(Counter(r.status for r in results))
        return BatchResult(
            batch_id=batch.batch_id,
            results=tuple(results),
            metrics=BatchMetrics(
                total=len(results), by_status=by, wall_ms=0, sum_task_ms=sum(r.timing.total_ms for r in results)
            ),
        )

    async def cancel(self, job_id: str) -> bool:
        return False

    def status(self, job_id: str) -> JobSnapshot | None:
        return None

    async def list_models(self) -> Sequence[ModelProfile]:
        return list(FAKE_MODELS)

    async def metrics(self, query: MetricsQuery) -> MetricsSummary:
        return MetricsSummary(
            jobs=0, succeeded=0, failed=0, escalated=0, validation_failures=0, cache_hits=0, retries=0
        )

    async def health(self) -> Sequence[ProviderHealth]:
        return [ProviderHealth(provider_id="fake", healthy=True, version="fake-1")]

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------- core


@dataclass(frozen=True)
class BenchSettings:
    model: str
    concurrency: tuple[int, ...] = DEFAULT_CONCURRENCY
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS
    reps: int = DEFAULT_REPS
    modes: tuple[str, ...] = ("warm", "cold")
    case_id: str = DEFAULT_CASE
    max_output_tokens: int = 256
    timeout_ms: int = 300_000
    sustained: int = 0
    server_parallel: int | None = None
    #: Fake only: inject an OOM into one sample of this (concurrency, context) condition.
    fake_oom_condition: tuple[int, int] | None = None


def is_oom(result: TaskResult) -> bool:
    if result.error is None:
        return False
    if result.error.code is ErrorCode.RESOURCE_EXHAUSTED:
        return True
    msg = result.error.safe_message.lower()
    return any(m in msg for m in _OOM_MARKERS)


def validated(result: TaskResult) -> bool:
    return result.status is Status.SUCCEEDED and bool(result.validation) and all(v.passed for v in result.validation)


def sample_record(result: TaskResult, latency_ms: float, **cond: Any) -> dict[str, Any]:
    gen = result.timing.generation_ms
    out = result.usage.output_tokens
    return {
        **cond,
        "latency_ms": round(latency_ms, 3),
        "service_total_ms": result.timing.total_ms,
        "prefill_ms": result.timing.prefill_ms,
        "generation_ms": gen,
        "input_tokens": result.usage.input_tokens,
        "output_tokens": out,
        "tokens_per_s": round(out / (gen / 1000), 3) if out is not None and gen else None,
        "success": result.status is Status.SUCCEEDED,
        "validated_success": validated(result),
        "status": result.status.value,
        "error_code": result.error.code.value if result.error else None,
        "oom": is_oom(result),
    }


def aggregate(samples: Sequence[dict[str, Any]], waves: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(samples)
    wall_s = sum(w["wall_ms"] for w in waves) / 1000
    toks = sum(s["output_tokens"] or 0 for s in samples)
    peaks = [w["peak_vram_mib"] for w in waves if w["peak_vram_mib"] is not None]
    offl = [w["offload"] for w in waves if w["offload"] is not None]
    return {
        "samples": n,
        "success_rate": None if n == 0 else round(sum(s["success"] for s in samples) / n, 4),
        "validated_success_rate": None if n == 0 else round(sum(s["validated_success"] for s in samples) / n, 4),
        "latency_ms": describe(s["latency_ms"] for s in samples),
        "prefill_ms": describe(s["prefill_ms"] for s in samples),
        "generation_ms": describe(s["generation_ms"] for s in samples),
        "tokens_per_s": describe(s["tokens_per_s"] for s in samples),
        "throughput_output_tokens_per_s": round(toks / wall_s, 3) if wall_s > 0 else None,
        "peak_vram_mib": max(peaks) if peaks else None,
        "offload_detected": (any(offl) if offl else None),
        "oom_count": sum(1 for s in samples if s["oom"]),
        "error_codes": dict(sorted(Counter(s["error_code"] for s in samples if s["error_code"]).items())),
    }


@dataclass
class BenchTarget:
    service: DelegateService
    probe: ModelProbe
    gpu: GpuMonitor
    clock: Clock
    environment: str


async def run_matrix(target: BenchTarget, settings: BenchSettings) -> dict[str, Any]:
    corpus = load_corpus()
    case = corpus.by_id()[settings.case_id]
    samples: list[dict[str, Any]] = []
    waves: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []
    for mode in settings.modes:
        for ctx in settings.contexts:
            for c in settings.concurrency:
                cond_samples: list[dict[str, Any]] = []
                cond_waves: list[dict[str, Any]] = []
                for rep in range(settings.reps):
                    if mode == "cold":
                        await target.probe.unload(settings.model)
                    elif rep == 0:
                        # Warm-up request, not recorded.
                        await target.service.execute(_bench_request(case, settings, f"warmup-{ctx}-{c}", ctx, c, False))
                    reqs = [
                        _bench_request(
                            case,
                            settings,
                            f"bench-{mode}-{ctx}-{c}-{rep}-{i}",
                            ctx,
                            c,
                            settings.fake_oom_condition == (c, ctx) and rep == 0 and i == c - 1,
                        )
                        for i in range(c)
                    ]
                    await target.gpu.start()
                    t0 = target.clock.monotonic()

                    async def timed(r: TaskRequest) -> tuple[TaskResult, float]:
                        s = target.clock.monotonic()
                        res = await target.service.execute(r)
                        return res, (target.clock.monotonic() - s) * 1000

                    outs = await asyncio.gather(*(timed(r) for r in reqs))
                    wall_ms = (target.clock.monotonic() - t0) * 1000
                    peak = await target.gpu.stop()
                    offload = offload_from_ps(await target.probe.loaded(), settings.model)
                    wave = {
                        "mode": mode,
                        "context_tokens": ctx,
                        "concurrency": c,
                        "rep": rep,
                        "wall_ms": round(wall_ms, 3),
                        "peak_vram_mib": peak,
                        "offload": offload,
                    }
                    cond_waves.append(wave)
                    for i, (res, lat) in enumerate(outs):
                        cond_samples.append(
                            sample_record(
                                res,
                                lat,
                                mode=mode,
                                context_tokens=ctx,
                                concurrency=c,
                                rep=rep,
                                index=i,
                                wave_peak_vram_mib=peak,
                                wave_offload=offload,
                            )
                        )
                conditions.append(
                    {"mode": mode, "context_tokens": ctx, "concurrency": c, **aggregate(cond_samples, cond_waves)}
                )
                samples.extend(cond_samples)
                waves.extend(cond_waves)
    return {"conditions": conditions, "waves": waves, "samples": samples}


def _bench_request(case: Any, settings: BenchSettings, tid: str, ctx: int, c: int, oom: bool) -> TaskRequest:
    from .run import RunSettings

    rs = RunSettings(context_tokens=ctx, max_output_tokens=settings.max_output_tokens, timeout_ms=settings.timeout_ms)
    req = build_request(case, settings.model, rs, "bench")
    meta = {**req.metadata, "bench_concurrency": str(c)}
    if oom:
        meta["bench_oom"] = "1"
    return req.model_copy(update={"task_id": tid, "metadata": meta})


async def run_sustained(target: BenchTarget, settings: BenchSettings, n: int) -> dict[str, Any]:
    """Submit ``n`` jobs as batches (<=64 per batch) and separate infrastructure completion from
    quality failures."""
    corpus = load_corpus()
    case = corpus.by_id()[settings.case_id]
    reqs = [_bench_request(case, settings, f"sustained-{i:03d}", settings.contexts[0], 1, False) for i in range(n)]
    results: list[TaskResult] = []
    order_ok = True
    t0 = target.clock.monotonic()
    await target.gpu.start()
    for start in range(0, n, 64):
        chunk = reqs[start : start + 64]
        br = await target.service.execute_batch(BatchRequest(batch_id=f"sustained-{start}", tasks=tuple(chunk)))
        order_ok &= [r.task_id for r in br.results] == [r.task_id for r in chunk]
        results.extend(br.results)
    peak = await target.gpu.stop()
    wall_ms = (target.clock.monotonic() - t0) * 1000
    infra_ok = [
        r
        for r in results
        if r.status in (Status.SUCCEEDED, Status.NEEDS_ESCALATION)
        or (r.error is not None and r.error.code.value in QUALITY_ERROR_CODES)
    ]
    quality_ok = [r for r in infra_ok if validated(r)]
    unvalidated = [r for r in results if r.status is Status.SUCCEEDED and not r.validation]
    return {
        "jobs_submitted": n,
        "results_returned": len(results),
        "missing_results": n - len(results),
        "order_preserved": order_ok,
        "infrastructure_completed": len(infra_ok),
        "infrastructure_completion_rate": round(len(infra_ok) / n, 4) if n else None,
        "infrastructure_target": 0.95,
        "quality_failures": len(infra_ok) - len(quality_ok),
        "validated_success_rate": round(len(quality_ok) / n, 4) if n else None,
        "unvalidated_successes": len(unvalidated),
        "status_counts": dict(sorted(Counter(r.status.value for r in results).items())),
        "error_codes": dict(sorted(Counter(r.error.code.value for r in results if r.error).items())),
        "oom_count": sum(1 for r in results if is_oom(r)),
        "wall_ms": round(wall_ms, 3),
        "peak_vram_mib": peak,
        "leaked_permits": None,
        "leaked_permits_note": "not observable through the DelegateService contract (see W7 contract proposal)",
    }


async def collect_metadata(target: BenchTarget, settings: BenchSettings) -> dict[str, Any]:
    models = {m.model_id: m for m in await target.service.list_models()}
    prof = models.get(settings.model)
    det = await target.probe.details(settings.model)
    return {
        "date": utc_iso(),
        "host": host_info(),
        "git": git_info(),
        "gpu": target.gpu.info(),
        "ollama_version": await target.probe.version(),
        "model": {
            "model_id": settings.model,
            "digest": prof.digest if prof else None,
            "quantization": det.get("quantization") or (prof.quantization if prof else None),
            "parameter_size": det.get("parameter_size"),
        },
        "providers": [h.model_dump(mode="json") for h in await target.service.health()],
        "server_parallel": settings.server_parallel,
    }


async def run_bench(target: BenchTarget, settings: BenchSettings) -> dict[str, Any]:
    meta = await collect_metadata(target, settings)
    report: dict[str, Any] = {
        "report_schema": REPORT_SCHEMA,
        "environment": target.environment,
        "notice": FAKE_NOTICE if target.environment == "fake" else "live measurement; see metadata",
        "generated_at": utc_iso(),
        "metadata": meta,
        "settings": {
            "model": settings.model,
            "concurrency": list(settings.concurrency),
            "contexts": list(settings.contexts),
            "reps": settings.reps,
            "modes": list(settings.modes),
            "case_id": settings.case_id,
            "max_output_tokens": settings.max_output_tokens,
            "timeout_ms": settings.timeout_ms,
            "percentile_method": "linear interpolation (inclusive)",
        },
    }
    if settings.sustained:
        report["sustained"] = await run_sustained(target, settings, settings.sustained)
    else:
        report.update(await run_matrix(target, settings))
    return report


def write_bench(report: dict[str, Any], out_dir: Path | None = None) -> list[Path]:
    env = report["environment"]
    out_dir = out_dir or (REPORTS_DIR / env)
    kind = "sustained" if "sustained" in report else "bench"
    stem = f"{kind}-{utc_stamp()}-{env}"
    paths = [out_dir / f"{stem}.json"]
    write_json(paths[0], report)
    if "samples" in report:
        paths.append(out_dir / f"{stem}-samples.csv")
        write_csv(paths[1], report["samples"], SAMPLE_COLUMNS)
        cond_cols = [
            "mode",
            "context_tokens",
            "concurrency",
            "samples",
            "success_rate",
            "validated_success_rate",
            "latency_median_ms",
            "latency_p50_ms",
            "latency_p95_ms",
            "tokens_per_s_median",
            "throughput_output_tokens_per_s",
            "peak_vram_mib",
            "offload_detected",
            "oom_count",
        ]
        rows = [
            {
                **c,
                "latency_median_ms": c["latency_ms"]["median"],
                "latency_p50_ms": c["latency_ms"]["p50"],
                "latency_p95_ms": c["latency_ms"]["p95"],
                "tokens_per_s_median": c["tokens_per_s"]["median"],
            }
            for c in report["conditions"]
        ]
        paths.append(out_dir / f"{stem}-conditions.csv")
        write_csv(paths[2], rows, cond_cols)
    return paths


def fake_target() -> BenchTarget:
    clock = FakeClock()
    svc = FakeBenchService(clock)
    return BenchTarget(service=svc, probe=svc.probe, gpu=FakeGpu(svc), clock=clock, environment="fake")


def _ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m evals.runners.bench", description="G4 benchmark harness.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fake", action="store_true", help="offline deterministic fake (default)")
    g.add_argument("--live", action="store_true", help="real service + Ollama + GPU")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--model", help="model id (default fake-small in fake mode)")
    ap.add_argument("--concurrency", type=_ints, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--contexts", type=_ints, default=DEFAULT_CONTEXTS)
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS)
    ap.add_argument("--modes", default="warm,cold")
    ap.add_argument("--case", default=DEFAULT_CASE)
    ap.add_argument("--max-output-tokens", type=int, default=256)
    ap.add_argument("--sustained", type=int, default=0, metavar="N", help="run an N-job sustained batch instead")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args(argv)
    if args.live and (args.config is None or args.model is None):
        ap.error("--live requires --config and --model")
    if args.reps < 1:
        ap.error("--reps must be >= 1")
    return args


async def amain(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    modes = tuple(m for m in args.modes.split(",") if m)
    if args.live:
        from multi_agent_delegate.service import build_service

        config = load_config(args.config)
        service = await build_service(with_eval_workspaces(config, load_corpus()))
        ollama = next((p for p in config.providers if p.kind == "ollama" and p.enabled), None)
        if ollama is None:
            print("no enabled ollama provider in config", file=sys.stderr)
            return 2
        target = BenchTarget(service, OllamaProbe(ollama.base_url), NvidiaSmiMonitor(), SystemClock(), "live")
        server_parallel: int | None = ollama.server_parallel
        oom = None
    else:
        target = fake_target()
        server_parallel = None
        oom = (4, 4096)
    settings = BenchSettings(
        model=args.model or FAKE_MODELS[0].model_id,
        concurrency=args.concurrency,
        contexts=args.contexts,
        reps=args.reps,
        modes=modes,
        case_id=args.case,
        max_output_tokens=args.max_output_tokens,
        sustained=args.sustained,
        server_parallel=server_parallel,
        fake_oom_condition=oom,
    )
    try:
        report = await run_bench(target, settings)
    finally:
        await target.probe.aclose()
        await target.service.aclose()
    paths = write_bench(report, args.out_dir)
    print(f"environment={report['environment']} model={settings.model}")
    if "sustained" in report:
        s = report["sustained"]
        print(
            f"  sustained n={s['jobs_submitted']} infra_completion={s['infrastructure_completion_rate']} "
            f"quality_failures={s['quality_failures']} order_preserved={s['order_preserved']}"
        )
    else:
        for c in report["conditions"]:
            lat = c["latency_ms"]
            print(
                f"  {c['mode']:4} ctx={c['context_tokens']:5} c={c['concurrency']} n={c['samples']:2} "
                f"p50={lat['p50']} p95={lat['p95']} ok={c['success_rate']} valid={c['validated_success_rate']} "
                f"vram={c['peak_vram_mib']} offload={c['offload_detected']} oom={c['oom_count']}"
            )
    if report["environment"] == "fake":
        print("  NOTE: " + FAKE_NOTICE)
    for p in paths:
        print(f"wrote {p}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(amain(argv))


if __name__ == "__main__":
    sys.exit(main())
