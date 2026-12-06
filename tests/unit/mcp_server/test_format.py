from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from multi_agent_delegate.contracts import DelegateError, ErrorCode, ErrorInfo
from multi_agent_delegate.contracts.models import (
    Artifact,
    ArtifactKind,
    BatchMetrics,
    BatchResult,
    Evidence,
    ExtractOutput,
    Finding,
    PatchOutput,
    ReviewOutput,
    Severity,
    Status,
    SummaryOutput,
    TaskOutput,
    TaskRequest,
    TaskResult,
    TextOutput,
    Timing,
    ValidationCheck,
    ValidationReport,
)
from multi_agent_delegate.mcp_server import format as fmt

SHA = "a" * 64


def _result(output: TaskOutput | None = None, **kw: Any) -> TaskResult:
    base: dict[str, Any] = {
        "task_id": "t1",
        "job_id": "job-t1",
        "status": Status.SUCCEEDED,
        "output": output or TextOutput(text="ok"),
        "timing": Timing(queue_ms=0, total_ms=1),
    }
    base.update(kw)
    return TaskResult(**base)


def _parse(text: str, budget: int) -> dict[str, Any]:
    assert fmt.estimate_tokens(text) <= budget, f"{fmt.estimate_tokens(text)} > {budget}"
    data: dict[str, Any] = json.loads(text)
    return data


def test_estimate_tokens_is_ceil_chars_over_three() -> None:
    assert fmt.estimate_tokens("") == 0
    assert fmt.estimate_tokens("abc") == 1
    assert fmt.estimate_tokens("abcd") == 2


def test_small_result_is_unchanged_with_notice() -> None:
    d = _parse(fmt.format_result(_result(), 2000), 2000)
    assert d["status"] == "succeeded"
    assert d["output"] == {"kind": "text", "text": "ok"}
    assert "worker model" in d["notice"].lower()
    assert "warnings" not in d
    assert "omitted" not in d


def test_existing_warnings_are_kept() -> None:
    d = _parse(fmt.format_result(_result(warnings=("w1",)), 2000), 2000)
    assert d["warnings"] == ["w1"]


def test_free_text_is_shortened_with_explicit_warning() -> None:
    long = "word " * 4000
    res = _result(SummaryOutput(summary=long, key_points=("a", "b")))
    d = _parse(fmt.format_result(res, 500), 500)
    out = d["output"]
    assert out["summary"].endswith(fmt.TRUNCATION_MARK)
    assert long.startswith(out["summary"][: -len(fmt.TRUNCATION_MARK)])
    assert out["key_points"] == ["a", "b"]  # structured part untouched
    assert any("output.summary shortened from 20000" in w for w in d["warnings"])
    assert "omitted" not in d


def test_validation_details_are_free_text() -> None:
    rep = ValidationReport(passed=False, checks=(ValidationCheck(name="lint", passed=False, detail="x" * 4000),))
    d = _parse(fmt.format_result(_result(validation=(rep,)), 400), 400)
    assert any("validation[0].checks[0].detail shortened" in w for w in d["warnings"])
    assert d["validation"][0]["checks"][0]["name"] == "lint"


def test_extract_data_is_omitted_whole_never_cut() -> None:
    data = {f"k{i}": "v" * 50 for i in range(200)}
    art = Artifact(
        path="out/data.json", sha256=SHA, content_type="application/json", byte_count=1, kind=ArtifactKind.DATA
    )
    res = _result(ExtractOutput(data=data), artifacts=(art,))
    d = _parse(fmt.format_result(res, 300), 300)
    assert "data" not in d["output"]
    assert d["output"]["kind"] == "extract"
    om = next(o for o in d["omitted"] if o["field"] == "output.data")
    assert om["reference"]["job_id"] == "job-t1"
    assert om["reference"]["artifacts"] == ["out/data.json"]
    assert any("output.data" in w and "omitted, not truncated" in w for w in d["warnings"])


def test_structured_payload_kept_intact_when_it_fits() -> None:
    data = {"items": list(range(50))}
    d = _parse(fmt.format_result(_result(ExtractOutput(data=data)), 2000), 2000)
    assert d["output"]["data"] == data


def test_patch_diff_omitted_and_description_shortened() -> None:
    diff = "--- a/x\n+++ b/x\n" + "+line\n" * 3000
    res = _result(PatchOutput(diff=diff, description="d" * 3000, expected_hashes={"x": SHA}))
    d = _parse(fmt.format_result(res, 400), 400)
    assert "diff" not in d["output"]
    assert any(o["field"] == "output.diff" for o in d["omitted"])
    # Whatever survived of the description is a prefix plus explicit marker, with a warning.
    desc = d["output"].get("description", "")
    if desc != "d" * 3000:
        assert any("output.description shortened" in w for w in d["warnings"])


def test_review_findings_never_partially_returned() -> None:
    ev = Evidence(path="src/a.py", start_line=1, end_line=2, content_sha256=SHA)
    findings = tuple(
        Finding(severity=Severity.HIGH, title=f"f{i}", detail="detail " * 30, evidence=(ev,)) for i in range(40)
    )
    d = _parse(fmt.format_result(_result(ReviewOutput(findings=findings, summary="s")), 600), 600)
    out = d["output"]
    assert "findings" not in out or len(out["findings"]) == 40


def test_last_resort_status_only() -> None:
    res = _result(warnings=tuple("w" * 300 for _ in range(30)))
    d = _parse(fmt.format_result(res, 100), 100)
    assert d["status"] == "succeeded"
    assert d["task_id"] == "t1"
    assert "reduced to status only" in d["warnings"][0]
    assert "31 warning(s) dropped" in d["warnings"][0]  # 30 original + metadata drop


def test_failed_result_keeps_error() -> None:
    err = ErrorInfo(code=ErrorCode.TIMEOUT, retryable=True, safe_message="deadline exceeded")
    res = TaskResult(task_id="t", status=Status.FAILED, error=err, timing=Timing(queue_ms=0, total_ms=1))
    d = _parse(fmt.format_result(res, 200), 200)
    assert d["error"] == {"code": "TIMEOUT", "retryable": True, "safe_message": "deadline exceeded"}


@settings(max_examples=40, deadline=None)
@given(
    text_len=st.integers(min_value=0, max_value=4000),
    data_items=st.integers(min_value=0, max_value=300),
    budget=st.integers(min_value=100, max_value=3000),
)
def test_bound_property(text_len: int, data_items: int, budget: int) -> None:
    data = {f"k{i}": i for i in range(data_items)}
    res = _result(
        ExtractOutput(data=data),
        validation=(
            ValidationReport(passed=True, checks=(ValidationCheck(name="c", passed=True, detail="x" * text_len),)),
        ),
    )
    d = _parse(fmt.format_result(res, budget), budget)
    out = d.get("output", {})
    if "data" in out:
        assert out["data"] == data  # never silently truncated
    else:
        assert any("output.data" in w or "reduced to status only" in w for w in d.get("warnings", []))


# ---------------------------------------------------------------- errors


def test_error_from_delegate_error() -> None:
    d = fmt.error_from_exception(DelegateError(ErrorCode.ACCESS_DENIED, "nope"))
    assert d == {"status": "failed", "error": {"code": "ACCESS_DENIED", "retryable": False, "safe_message": "nope"}}


def test_error_cancelled_status() -> None:
    assert fmt.error_from_exception(DelegateError(ErrorCode.CANCELLED, "c"))["status"] == "cancelled"


def test_error_from_validation_error_does_not_echo_input() -> None:
    with pytest.raises(ValidationError) as ei:
        TaskRequest(task_id="t", task_type="summarize", prompt="p", workspace_id="w", relative_paths=("../SECRET",))  # type: ignore[arg-type]
    d = fmt.error_from_exception(ei.value)
    assert d["error"]["code"] == "INVALID_INPUT"
    assert "relative_paths" in d["error"]["safe_message"]
    assert "SECRET" not in d["error"]["safe_message"]


def test_error_from_timeout_and_unknown() -> None:
    assert fmt.error_from_exception(TimeoutError())["error"]["code"] == "TIMEOUT"
    d = fmt.error_from_exception(RuntimeError("C:\\secret\\path leaked"))
    assert d["error"]["code"] == "PROVIDER_ERROR"
    assert "secret" not in d["error"]["safe_message"]


# ---------------------------------------------------------------- batch and generic json


def _batch(results: list[TaskResult]) -> BatchResult:
    return BatchResult(
        batch_id="b1",
        results=tuple(results),
        metrics=BatchMetrics(total=len(results), by_status={Status.SUCCEEDED: len(results)}, wall_ms=1, sum_task_ms=1),
    )


def test_batch_preserves_order_ids_and_bounds() -> None:
    rs = [_result(SummaryOutput(summary="s" * 5000), task_id=f"t{i}", job_id=f"j{i}") for i in range(5)]
    d = _parse(fmt.format_batch(_batch(rs), 1500), 1500)
    assert [r["task_id"] for r in d["results"]] == [f"t{i}" for i in range(5)]
    assert all(r["status"] == "succeeded" for r in d["results"])
    assert "notice" in d
    assert all("notice" not in r for r in d["results"])


def test_batch_drops_whole_outputs_when_floor_exceeded() -> None:
    rs = [_result(ExtractOutput(data={"k": "v" * 200}), task_id=f"t{i}", job_id=f"j{i}") for i in range(30)]
    text = fmt.format_batch(_batch(rs), 1000)
    d = json.loads(text)
    assert len(d["results"]) == 30
    for r in d["results"]:
        if "output" in r and "data" in r["output"]:
            assert r["output"]["data"] == {"k": "v" * 200}
        else:
            notes = r.get("warnings", []) + d.get("warnings", [])
            assert any("omitted, not truncated" in w or "reduced to status only" in w for w in notes)


def test_format_json_cuts_lists_by_whole_items() -> None:
    body = {"models": [{"id": i, "pad": "x" * 100} for i in range(100)]}
    d = _parse(fmt.format_json(body, 500, list_key="models"), 500)
    assert 0 < len(d["models"]) < 100
    assert d["models"][0] == {"id": 0, "pad": "x" * 100}
    assert "of 100 whole items" in d["warnings"][0]


def test_format_json_fits() -> None:
    assert json.loads(fmt.format_json({"a": 1}, 100)) == {"a": 1}
