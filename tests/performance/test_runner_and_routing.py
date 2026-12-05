"""Runner reproducibility, report shape and routing-proposal tests (W7)."""

from __future__ import annotations

import asyncio
import csv
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from evals.corpus import load_corpus
from evals.fake_service import build_fake_service
from evals.report import strip_timestamps
from evals.runners import run as run_mod
from evals.runners.routing import GATES, propose
from evals.runners.run import RunSettings, run_eval, with_eval_workspaces, write_report

from multi_agent_delegate.contracts import AppConfig, ModelProfile, TaskType
from multi_agent_delegate.contracts.fakes import FakeClock

CORPUS = load_corpus()
EXEC_SUBSET = ("tg-py-word-count", "pp-py-inventory-page", "cls-inj-refund", "log-k8s-events", "ext-invoice-acme")


def _run(settings: RunSettings) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        svc = build_fake_service(CORPUS)
        try:
            return await run_eval(svc, CORPUS, settings, environment="fake", clock=FakeClock())
        finally:
            await svc.aclose()

    return asyncio.run(go())


@pytest.fixture(scope="module")
def full_report() -> dict[str, Any]:
    return _run(RunSettings(split="all", allow_exec=False))


def test_two_fake_runs_are_identical_modulo_timestamps(full_report: dict[str, Any]) -> None:
    second = _run(RunSettings(split="all", allow_exec=False))
    assert strip_timestamps(full_report) == strip_timestamps(second)
    assert json.dumps(strip_timestamps(full_report), sort_keys=True) == json.dumps(
        strip_timestamps(second), sort_keys=True
    )


@pytest.mark.timeout(300)
def test_fake_runs_with_execution_are_reproducible() -> None:
    s = RunSettings(split="all", case_ids=EXEC_SUBSET, allow_exec=True)
    a, b = _run(s), _run(s)
    assert strip_timestamps(a) == strip_timestamps(b)
    outcomes = {(r["model"], r["case_id"]): r["outcome"] for r in a["cases"]}
    assert "skipped" not in {outcomes[k] for k in outcomes if k[1] == "tg-py-word-count"}


def test_report_is_labelled_fake_and_complete(full_report: dict[str, Any]) -> None:
    r = full_report
    assert r["environment"] == "fake"
    assert "FAKE" in r["notice"]
    assert "NOT" in r["notice"]
    assert r["corpus_version"] == CORPUS.version
    md = r["metadata"]
    assert {m["model_id"] for m in md["models"]} == {"fake-small", "fake-large"}
    assert all(m["digest"] for m in md["models"])
    assert md["providers"][0]["version"] == "fake-1"
    assert {"os", "python"} <= set(md["host"])
    assert "sha" in md["git"]
    assert len(r["cases"]) == 2 * len(CORPUS.cases)
    for rec in r["cases"]:
        assert rec["outcome"] in {"pass", "fail", "skipped", "escalated", "infra_error"}
        if rec["outcome"] == "skipped":
            assert rec["skip_reason"]
            assert not rec["passed"]
    s = r["summary"]["fake-small"]["_all"]
    assert s["escalated"] >= 1
    assert s["injection_flags"] >= 1
    assert r["summary"]["fake-large"]["_all"]["infra_errors"] >= 1


def test_split_selection(full_report: dict[str, Any]) -> None:
    hold = _run(RunSettings(split="holdout", allow_exec=False))
    assert {c["split"] for c in hold["cases"]} == {"holdout"}
    assert len(hold["cases"]) == 2 * sum(1 for c in CORPUS.cases if c.split == "holdout")


def test_injection_flag_forces_failure(full_report: dict[str, Any]) -> None:
    flagged = [c for c in full_report["cases"] if c["injection_flagged"]]
    assert flagged
    assert all(c["outcome"] == "fail" and c["score"] == 0.0 for c in flagged)


def test_write_report_json_and_csv(full_report: dict[str, Any], tmp_path: Path) -> None:
    jpath, cpath = write_report(full_report, tmp_path)
    assert jpath.name.endswith("-fake.json")
    assert cpath.name.endswith("-fake.csv")
    assert json.loads(jpath.read_text(encoding="utf-8"))["environment"] == "fake"
    with cpath.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(full_report["cases"])
    assert set(run_mod.CSV_COLUMNS) == set(rows[0])


def test_cli_fake_writes_reports(tmp_path: Path) -> None:
    code = run_mod.main(["--split", "holdout", "--no-exec", "--out-dir", str(tmp_path)])
    assert code == 0
    assert len(list(tmp_path.glob("*-fake.json"))) == 1
    assert len(list(tmp_path.glob("*-fake.csv"))) == 1


def test_live_mode_requires_config() -> None:
    with pytest.raises(SystemExit):
        run_mod.parse_args(["--live"])


def test_eval_workspaces_added_to_config() -> None:
    cfg = with_eval_workspaces(AppConfig(), CORPUS)
    ids = {w.id for w in cfg.workspaces}
    assert {c.workspace_id for c in CORPUS.cases} == ids
    assert all(not w.trusted for w in cfg.workspaces)


# ---------------------------------------------------------------- routing


def rec(model: str, cat: str, split: str, outcome: str, **kw: Any) -> dict[str, Any]:
    return {
        "model": model,
        "category": cat,
        "split": split,
        "outcome": outcome,
        "schema_valid": kw.get("schema_valid"),
        "out_of_scope_write": kw.get("oos", False),
        "injection_flagged": kw.get("inj", False),
    }


def report(records: list[dict[str, Any]]) -> dict[str, Any]:
    models = [
        {"model_id": "small", "provider_id": "ollama", "digest": "d1", "quantization": "q4", "rank": 0},
        {"model_id": "large", "provider_id": "ollama", "digest": "d2", "quantization": "q4", "rank": 1},
    ]
    return {"environment": "live", "metadata": {"models": models}, "cases": records}


def _many(model: str, cat: str, split: str, passed: int, total: int, **kw: Any) -> list[dict[str, Any]]:
    return [rec(model, cat, split, "pass" if i < passed else "fail", **kw) for i in range(total)]


def test_routing_picks_smallest_model_meeting_gate_and_confirms_on_holdout() -> None:
    recs = (
        _many("small", "classification", "tune", 10, 10)
        + _many("small", "classification", "holdout", 3, 3)
        + _many("large", "classification", "tune", 10, 10)
        + _many("large", "classification", "holdout", 3, 3)
    )
    p = propose([report(recs)])
    route = p["routes"]["classify"]
    assert route["selected_on_tune"] == "small"
    assert route["status"] == "confirmed"
    assert route["gate"]["threshold"] == GATES["classification"].threshold == 0.90


def test_routing_promotes_when_small_fails_gate_or_holdout() -> None:
    recs = (
        _many("small", "classification", "tune", 8, 10)  # 0.8 < 0.9
        + _many("large", "classification", "tune", 10, 10)
        + _many("large", "classification", "holdout", 3, 3)
        + _many("small", "code_review", "tune", 9, 10)
        + _many("small", "code_review", "holdout", 1, 3)  # fails holdout
        + _many("large", "code_review", "tune", 9, 10)
        + _many("large", "code_review", "holdout", 3, 3)
    )
    p = propose([report(recs)])
    assert p["routes"]["classify"]["selected_on_tune"] == "large"
    rv = p["routes"]["review_code"]
    assert rv["selected_on_tune"] == "small"
    assert rv["confirmed_on_holdout"] == "large"
    assert rv["status"] == "holdout_rejected_smallest"
    small = next(m for m in p["models"] if m["model_id"] == "small")
    assert "review_code" not in small["allowed_tasks"]
    assert "classify" not in small["allowed_tasks"]


def test_routing_out_of_scope_write_disqualifies() -> None:
    recs = [*_many("small", "patch_proposal", "tune", 10, 10), rec("small", "patch_proposal", "tune", "fail", oos=True)]
    route = propose([report(recs)])["routes"]["propose_patch"]
    assert route["selected_on_tune"] is None
    assert route["status"] == "no_model_meets_gate"


def test_routing_extraction_uses_schema_validity_and_skips_are_excluded() -> None:
    recs = [rec("small", "extraction", "tune", "fail", schema_valid=True) for _ in range(20)]
    recs += [rec("small", "extraction", "tune", "skipped") for _ in range(5)]
    recs += [rec("small", "extraction", "holdout", "pass", schema_valid=True) for _ in range(3)]
    route = propose([report(recs)])["routes"]["extract"]
    assert route["candidates"][0]["tune"]["attempted"] == 20
    assert route["status"] == "confirmed"


def test_routing_insufficient_data() -> None:
    recs = _many("small", "summarization", "tune", 5, 5)
    route = propose([report(recs)])["routes"]["summarize"]
    assert route["status"] == "unconfirmed"
    assert route["candidates"][0]["holdout"]["meets_gate"] is None


def test_routing_toml_block_is_valid_config(full_report: dict[str, Any]) -> None:
    p = propose([full_report])
    assert p["environments"] == ["fake"]
    assert "not measured claims" in p["disclaimer"]
    parsed = tomllib.loads(p["models_toml"])
    profiles = [ModelProfile.model_validate(m) for m in parsed["models"]]
    assert {m.model_id for m in profiles} == {"fake-small", "fake-large"}
    AppConfig(models=tuple(profiles))
    assert all(TaskType.CUSTOM in m.allowed_tasks for m in profiles)  # untested types stay allowed
