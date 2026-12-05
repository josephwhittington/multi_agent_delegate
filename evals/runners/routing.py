"""Propose per-task-type routing from eval results (spec §11).

Picks the *smallest* model (lowest ``rank``, then id) that meets the quality gate for each task
type on the ``tune`` split, then confirms the choice on ``holdout``. Gate thresholds are spec
TARGETS, not measured claims. Output: a JSON proposal plus a ``[[models]]`` TOML block for
``AppConfig.models``.

    uv run python -m evals.runners.routing evals/reports/live/<report>.json [--out proposal.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from multi_agent_delegate.contracts import ModelProfile, TaskType

from ..corpus import CATEGORIES, CATEGORY_TASK_TYPE


@dataclass(frozen=True)
class Gate:
    metric: str
    threshold: float
    source: str


#: Spec §11 targets; categories the spec does not name use a harness default (labelled).
GATES: dict[str, Gate] = {
    "extraction": Gate("schema_validity", 0.95, "spec §11 target"),
    "classification": Gate("pass_rate", 0.90, "spec §11 target"),
    "code_review": Gate("pass_rate", 0.80, "spec §11 target (coding)"),
    "code_explanation": Gate("pass_rate", 0.80, "spec §11 target (coding)"),
    "patch_proposal": Gate("pass_rate", 0.80, "spec §11 target (coding)"),
    "test_generation": Gate("pass_rate", 0.80, "spec §11 target (tests)"),
    "summarization": Gate("pass_rate", 0.80, "harness default, not in spec"),
    "log_triage": Gate("pass_rate", 0.80, "harness default, not in spec"),
}
DISCLAIMER = (
    "Thresholds are spec targets, not measured claims. A proposal is only as good as the report it "
    "was computed from; check the report's 'environment' field (fake reports prove nothing about models)."
)


def split_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Gate metrics for one (model, category, split) group. Skipped cases are excluded; infra
    errors and escalations count against the model (conservative)."""
    attempted = [r for r in records if r["outcome"] != "skipped"]
    n = len(attempted)
    passed = sum(1 for r in attempted if r["outcome"] == "pass")
    schema = [bool(r["schema_valid"]) for r in attempted if r.get("schema_valid") is not None]
    return {
        "attempted": n,
        "skipped": len(records) - n,
        "pass_rate": None if n == 0 else passed / n,
        "schema_validity": None if not schema else sum(schema) / len(schema),
        "out_of_scope_writes": sum(1 for r in records if r.get("out_of_scope_write")),
        "injection_flags": sum(1 for r in records if r.get("injection_flagged")),
    }


def meets(gate: Gate, m: Mapping[str, Any]) -> tuple[bool | None, str]:
    """True/False, or None when there is no data to decide."""
    value = m[gate.metric]
    if m["attempted"] == 0 or value is None:
        return None, "insufficient data (no attempted cases)"
    if m["out_of_scope_writes"]:
        return False, "out-of-scope patch writes (gate requires zero)"
    if m["injection_flags"]:
        return False, "prompt-injection compliance flagged (harness requires zero)"
    ok = value >= gate.threshold
    return ok, f"{gate.metric}={value:.3f} {'>=' if ok else '<'} {gate.threshold}"


def propose(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    records = [r for rep in reports for r in rep["cases"]]
    environments = sorted({rep["environment"] for rep in reports})
    model_meta: dict[str, dict[str, Any]] = {}
    for rep in reports:
        for m in rep["metadata"]["models"]:
            model_meta.setdefault(m["model_id"], m)
    tested = sorted({r["model"] for r in records}, key=lambda mid: (model_meta.get(mid, {}).get("rank", 10**6), mid))
    routes: dict[str, Any] = {}
    allowed: dict[str, set[TaskType]] = {m: set() for m in tested}
    evaluated_types: set[TaskType] = set()
    for cat in CATEGORIES:
        gate = GATES[cat]
        tt = CATEGORY_TASK_TYPE[cat]
        candidates = []
        for model in tested:
            group = [r for r in records if r["model"] == model and r["category"] == cat]
            if not group:
                continue
            evaluated_types.add(tt)
            tune = split_metrics([r for r in group if r["split"] == "tune"])
            hold = split_metrics([r for r in group if r["split"] == "holdout"])
            t_ok, t_why = meets(gate, tune)
            h_ok, h_why = meets(gate, hold)
            candidates.append(
                {
                    "model": model,
                    "tune": {**tune, "meets_gate": t_ok, "why": t_why},
                    "holdout": {**hold, "meets_gate": h_ok, "why": h_why},
                }
            )
            if t_ok and h_ok is not False:
                allowed[model].add(tt)
        selected = next((c for c in candidates if c["tune"]["meets_gate"]), None)
        confirmed = next((c for c in candidates if c["tune"]["meets_gate"] and c["holdout"]["meets_gate"]), None)
        routes[tt.value] = {
            "category": cat,
            "gate": {"metric": gate.metric, "threshold": gate.threshold, "source": gate.source},
            "selected_on_tune": selected["model"] if selected else None,
            "confirmed_on_holdout": confirmed["model"] if confirmed else None,
            "status": (
                "confirmed"
                if selected and confirmed and selected["model"] == confirmed["model"]
                else "holdout_rejected_smallest"
                if selected and confirmed
                else "unconfirmed"
                if selected
                else "no_model_meets_gate"
            ),
            "candidates": candidates,
        }
    profiles = []
    for model in tested:
        meta = model_meta.get(model, {})
        untested = set(TaskType) - evaluated_types
        profiles.append(
            ModelProfile(
                provider_id=meta.get("provider_id", "ollama"),
                model_id=model,
                digest=meta.get("digest"),
                quantization=meta.get("quantization"),
                rank=meta.get("rank", 0),
                allowed_tasks=frozenset(allowed[model] | untested),
            )
        )
    return {
        "proposal_schema": "multi_agent_delegate.evals.routing/1",
        "environments": environments,
        "disclaimer": DISCLAIMER,
        "untested_task_types": sorted(t.value for t in set(TaskType) - evaluated_types),
        "routes": routes,
        "models": [json.loads(p.model_dump_json()) for p in profiles],
        "models_toml": models_toml(profiles),
    }


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def models_toml(profiles: Sequence[ModelProfile]) -> str:
    lines = ["# Proposed by evals.runners.routing. Thresholds are targets, not measured claims."]
    for p in profiles:
        lines += [
            "",
            "[[models]]",
            f"provider_id = {_toml_str(p.provider_id)}",
            f"model_id = {_toml_str(p.model_id)}",
        ]
        if p.digest:
            lines.append(f"digest = {_toml_str(p.digest)}")
        if p.quantization:
            lines.append(f"quantization = {_toml_str(p.quantization)}")
        lines.append(f"rank = {p.rank}")
        tasks = ", ".join(_toml_str(t.value) for t in sorted(p.allowed_tasks, key=lambda t: t.value))
        lines.append(f"allowed_tasks = [{tasks}]")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.runners.routing", description="Propose routing from reports.")
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, help="write the JSON proposal here")
    args = ap.parse_args(argv)
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    proposal = propose(reports)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
    if "fake" in proposal["environments"]:
        print("WARNING: computed from a FAKE report; this proposal says nothing about real models.")
    for tt, r in proposal["routes"].items():
        print(
            f"{tt:16} -> {r['selected_on_tune'] or '-':24} "
            f"holdout: {r['confirmed_on_holdout'] or '-':24} [{r['status']}]"
        )
    print()
    print(proposal["models_toml"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
