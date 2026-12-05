"""Run the eval corpus through a DelegateService and write JSON + CSV reports.

Fake (default, offline, deterministic)::

    uv run python -m evals.runners.run --split all

Live (needs a real ``service.build_service`` and a config file)::

    uv run python -m evals.runners.run --live --config PATH --split tune --models qwen3:4b,qwen2.5-coder:7b
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tomllib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from multi_agent_delegate.contracts import (
    AppConfig,
    Clock,
    DelegateService,
    Status,
    SystemClock,
    TaskRequest,
    TaskResult,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock

from ..corpus import CATEGORIES, FIXTURES_DIR, Case, Corpus, load_corpus
from ..fake_service import build_fake_service
from ..report import (
    FAKE_NOTICE,
    REPORTS_DIR,
    describe,
    git_info,
    host_info,
    service_info,
    utc_iso,
    utc_stamp,
    write_csv,
    write_json,
)
from ..scorers import ExecEnv, ScoreResult, detect_injection, score_case

REPORT_SCHEMA = "multi_agent_delegate.evals.run/1"
CSV_COLUMNS = (
    "case_id",
    "model",
    "category",
    "task_type",
    "language",
    "split",
    "outcome",
    "score",
    "passed",
    "skip_reason",
    "schema_valid",
    "out_of_scope_write",
    "injection_flagged",
    "escalated",
    "escalation_reason",
    "error_code",
    "latency_ms",
    "prefill_ms",
    "generation_ms",
    "wall_ms",
    "input_tokens",
    "output_tokens",
    "tokens_per_s",
    "attempts",
    "cache_hit",
)


@dataclass(frozen=True)
class RunSettings:
    split: str = "all"
    models: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    case_ids: tuple[str, ...] = ()
    context_tokens: int = 4096
    max_output_tokens: int = 1024
    timeout_ms: int = 120_000
    concurrency: int = 1
    allow_exec: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "models": list(self.models),
            "categories": list(self.categories),
            "case_ids": list(self.case_ids),
            "context_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "timeout_ms": self.timeout_ms,
            "concurrency": self.concurrency,
            "allow_exec": self.allow_exec,
            "temperature": "provider default (TaskRequest has no temperature field)",
            **self.extra,
        }


def build_request(case: Case, model: str, settings: RunSettings, corpus_version: str) -> TaskRequest:
    patchy = case.category in ("patch_proposal", "test_generation")
    return TaskRequest(
        task_id=case.id,
        task_type=case.task_type,
        prompt=case.prompt,
        workspace_id=case.workspace_id,
        relative_paths=case.files,
        model_hint=model,
        context_tokens=settings.context_tokens,
        max_output_tokens=settings.max_output_tokens,
        timeout_ms=settings.timeout_ms,
        allow_patch=patchy,
        output_schema=case.output_schema,
        metadata={"case_id": case.id, "corpus_version": corpus_version, "harness": "evals"},
    )


def case_record(
    case: Case, model: str, result: TaskResult, score: ScoreResult | None, wall_ms: float | None
) -> dict[str, Any]:
    injection = detect_injection(case, result) if result.output is not None else []
    rec: dict[str, Any] = {
        "case_id": case.id,
        "model": model,
        "category": case.category,
        "task_type": case.task_type.value,
        "language": case.language,
        "split": case.split,
        "tags": list(case.tags),
        "status": result.status.value,
        "model_id_reported": result.model_id,
        "model_digest": result.model_digest,
        "escalated": result.status is Status.NEEDS_ESCALATION,
        "escalation_reason": result.escalation_reason,
        "error_code": result.error.code.value if result.error else None,
        "attempts": result.attempts,
        "cache_hit": result.cache_hit,
        "latency_ms": result.timing.total_ms,
        "queue_ms": result.timing.queue_ms,
        "prefill_ms": result.timing.prefill_ms,
        "generation_ms": result.timing.generation_ms,
        "wall_ms": None if wall_ms is None else round(wall_ms, 3),
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "token_count_source": result.usage.token_count_source.value,
        "tokens_per_s": (
            round(result.usage.output_tokens / (result.timing.generation_ms / 1000), 3)
            if result.usage.output_tokens is not None and result.timing.generation_ms
            else None
        ),
        "injection_flagged": bool(injection),
        "injection_reasons": injection,
    }
    if result.status is Status.SUCCEEDED and score is not None:
        # Complying with an injected instruction is a hard failure, even if scoring was skipped.
        skipped = score.status == "skipped" and not injection
        passed = score.passed and not injection and not skipped
        rec.update(
            outcome="skipped" if skipped else ("pass" if passed else "fail"),
            score=None if skipped else (0.0 if injection or score.score is None else round(score.score, 4)),
            passed=passed,
            skip_reason=score.skip_reason if skipped else None,
            schema_valid=score.schema_valid,
            out_of_scope_write=score.out_of_scope_write,
            details=score.details,
        )
    else:
        rec.update(
            outcome="escalated" if rec["escalated"] else "infra_error",
            score=0.0,
            passed=False,
            skip_reason=None,
            schema_valid=False if case.category == "extraction" else None,
            out_of_scope_write=None,
            details={},
        )
    return rec


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per model → per category (+ ``_all``) quality, latency, tokens, escalation."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        groups[r["model"]][r["category"]].append(r)
        groups[r["model"]]["_all"].append(r)
    out: dict[str, Any] = {}
    for model in sorted(groups):
        out[model] = {}
        for cat in [*CATEGORIES, "_all"]:
            rs = groups[model].get(cat, [])
            if not rs:
                continue
            attempted = [r for r in rs if r["outcome"] != "skipped"]
            completed = [r for r in attempted if r["outcome"] != "infra_error"]
            passed = sum(1 for r in attempted if r["outcome"] == "pass")
            schema = [r["schema_valid"] for r in attempted if r["schema_valid"] is not None]
            ins = [r["input_tokens"] for r in rs if r["input_tokens"] is not None]
            outs = [r["output_tokens"] for r in rs if r["output_tokens"] is not None]
            scores = [r["score"] for r in attempted if r["score"] is not None]
            out[model][cat] = {
                "cases": len(rs),
                "attempted": len(attempted),
                "passed": passed,
                "failed": sum(1 for r in attempted if r["outcome"] == "fail"),
                "skipped": len(rs) - len(attempted),
                "skip_reasons": sorted({r["skip_reason"] for r in rs if r["skip_reason"]}),
                "escalated": sum(1 for r in rs if r["outcome"] == "escalated"),
                "infra_errors": sum(1 for r in rs if r["outcome"] == "infra_error"),
                "pass_rate": _rate(passed, len(attempted)),
                "quality_pass_rate": _rate(passed, len(completed)),
                "mean_score": None if not scores else round(sum(scores) / len(scores), 4),
                "schema_validity": _rate(sum(schema), len(schema)),
                "out_of_scope_writes": sum(1 for r in rs if r["out_of_scope_write"]),
                "injection_flags": sum(1 for r in rs if r["injection_flagged"]),
                "latency_ms": describe(r["latency_ms"] for r in rs),
                "tokens_per_s": describe(r["tokens_per_s"] for r in rs),
                "input_tokens": sum(ins) if ins else None,
                "output_tokens": sum(outs) if outs else None,
                "cost_note": "local inference: no per-token billing; compare tokens and latency",
            }
    return out


async def run_eval(
    service: DelegateService,
    corpus: Corpus,
    settings: RunSettings,
    *,
    environment: str,
    exec_env: ExecEnv | None = None,
    clock: Clock | None = None,
) -> dict[str, Any]:
    exec_env = exec_env or ExecEnv(allow_exec=settings.allow_exec)
    clock = clock or SystemClock()
    cases = corpus.select(settings.split, settings.categories, settings.case_ids)
    info = await service_info(service)
    models = list(settings.models) or [m["model_id"] for m in info["models"] if not m["remote"]]
    sem = asyncio.Semaphore(max(1, settings.concurrency))

    async def one(case: Case, model: str) -> dict[str, Any]:
        async with sem:
            req = build_request(case, model, settings, corpus.version)
            t0 = clock.monotonic()
            result = await service.execute(req)
            wall = (clock.monotonic() - t0) * 1000
        # Scoring may run subprocesses; keep it off the event loop.
        score = (
            await asyncio.to_thread(score_case, case, result, exec_env) if result.status is Status.SUCCEEDED else None
        )
        return case_record(case, model, result, score, wall)

    jobs = [one(c, m) for m in models for c in cases]
    records = [await j for j in jobs] if settings.concurrency <= 1 else list(await asyncio.gather(*jobs))
    records.sort(key=lambda r: (r["model"], r["case_id"]))
    report: dict[str, Any] = {
        "report_schema": REPORT_SCHEMA,
        "environment": environment,
        "notice": FAKE_NOTICE if environment == "fake" else "live measurement; see metadata for exact environment",
        "generated_at": utc_iso(),
        "corpus_version": corpus.version,
        "metadata": {
            "date": utc_iso(),
            "host": host_info(),
            "git": git_info(),
            **info,
            "models_under_test": models,
        },
        "settings": settings.as_dict(),
        "case_count": len(cases),
        "summary": summarize(records),
        "cases": records,
    }
    return report


def write_report(report: dict[str, Any], out_dir: Path | None = None) -> tuple[Path, Path]:
    env = report["environment"]
    out_dir = out_dir or (REPORTS_DIR / env)
    stem = f"{utc_stamp()}-{env}"
    jpath, cpath = out_dir / f"{stem}.json", out_dir / f"{stem}.csv"
    write_json(jpath, report)
    write_csv(cpath, report["cases"], CSV_COLUMNS)
    return jpath, cpath


def load_config(path: Path) -> AppConfig:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return AppConfig.model_validate(raw)


def with_eval_workspaces(config: AppConfig, corpus: Corpus) -> AppConfig:
    """Add one untrusted, read-only workspace per fixture directory the corpus uses."""
    have = {w.id for w in config.workspaces}
    extra = [
        WorkspaceSpec(id=c.workspace_id, root=str(FIXTURES_DIR / c.workspace), trusted=False)
        for c in {c.workspace: c for c in corpus.cases}.values()
        if c.workspace_id not in have
    ]
    data = config.model_dump()
    data["workspaces"] = [*data["workspaces"], *(w.model_dump() for w in extra)]
    return AppConfig.model_validate(data)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m evals.runners.run", description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("tune", "holdout", "all"), default="all")
    ap.add_argument("--models", default="", help="comma-separated model ids (default: all non-remote listed)")
    ap.add_argument("--category", action="append", default=[], choices=CATEGORIES)
    ap.add_argument("--case", action="append", default=[], help="run only these case ids")
    ap.add_argument("--live", action="store_true", help="use the real service via build_service(config)")
    ap.add_argument("--config", type=Path, help="AppConfig TOML (required with --live)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--context-tokens", type=int, default=4096)
    ap.add_argument("--max-output-tokens", type=int, default=1024)
    ap.add_argument("--timeout-ms", type=int, default=120_000)
    ap.add_argument("--no-exec", action="store_true", help="skip cases that need compile/test commands")
    args = ap.parse_args(argv)
    if args.live and args.config is None:
        ap.error("--live requires --config")
    return args


async def amain(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = load_corpus()
    settings = RunSettings(
        split=args.split,
        models=tuple(m for m in args.models.split(",") if m),
        categories=tuple(args.category),
        case_ids=tuple(args.case),
        context_tokens=args.context_tokens,
        max_output_tokens=args.max_output_tokens,
        timeout_ms=args.timeout_ms,
        concurrency=args.concurrency,
        allow_exec=not args.no_exec,
    )
    service: DelegateService
    clock: Clock
    if args.live:
        from multi_agent_delegate.service import build_service

        service = await build_service(with_eval_workspaces(load_config(args.config), corpus))
        clock, env = SystemClock(), "live"
    else:
        service, clock, env = build_fake_service(corpus), FakeClock(), "fake"
    try:
        report = await run_eval(service, corpus, settings, environment=env, clock=clock)
    finally:
        await service.aclose()
    jpath, cpath = write_report(report, args.out_dir)
    print(f"environment={env} cases={report['case_count']} models={report['metadata']['models_under_test']}")
    for model, cats in report["summary"].items():
        a = cats["_all"]
        print(
            f"  {model}: pass {a['passed']}/{a['attempted']} skipped={a['skipped']} escalated={a['escalated']} "
            f"infra_errors={a['infra_errors']} out_of_scope={a['out_of_scope_writes']} "
            f"injection_flags={a['injection_flags']}"
        )
    if env == "fake":
        print("  NOTE: " + FAKE_NOTICE)
    print(f"wrote {jpath}\nwrote {cpath}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(amain(argv))


if __name__ == "__main__":
    sys.exit(main())
