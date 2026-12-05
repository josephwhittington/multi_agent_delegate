"""Serialization, validation and compatibility contracts for the shared models."""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from multi_agent_delegate.contracts import DelegateError, ErrorCode, ErrorInfo
from multi_agent_delegate.contracts.models import (
    EXPECTED_OUTPUT_KIND,
    SCHEMA_VERSION,
    STATUS_TRANSITIONS,
    TERMINAL_STATUSES,
    Artifact,
    ArtifactKind,
    BatchRequest,
    CacheKey,
    ClassifyOutput,
    Evidence,
    PatchOutput,
    Status,
    TaskOutput,
    TaskRequest,
    TaskResult,
    TaskType,
    TextOutput,
    Timing,
    Usage,
    ValidationCheck,
    ValidationReport,
)

H = "0" * 64


def req(**kw: object) -> TaskRequest:
    base: dict[str, object] = {"task_id": "t1", "task_type": "summarize", "prompt": "p", "workspace_id": "ws"}
    base.update(kw)
    return TaskRequest.model_validate(base)


class TestTaskRequest:
    def test_defaults_are_safe(self) -> None:
        r = req()
        assert r.schema_version == SCHEMA_VERSION
        assert r.allow_remote is False
        assert r.allow_patch is False
        assert r.relative_paths == ()

    def test_round_trip_json(self) -> None:
        r = req(relative_paths=["src/a.py", "docs\\b.md"], dependency_ids=["t0"], metadata={"k": "v"})
        assert TaskRequest.model_validate_json(r.model_dump_json()) == r

    @pytest.mark.parametrize(
        "path",
        [
            "/etc/passwd",
            "C:\\Windows\\x",
            "c:/x",
            "\\\\server\\share\\x",
            "../x",
            "a/../../b",
            "a\\..\\b",
            "",
            "a\x00b",
        ],
    )
    def test_rejects_non_relative_paths(self, path: str) -> None:
        with pytest.raises(ValidationError):
            req(relative_paths=[path])

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            req(surprise=1)

    def test_rejects_unsupported_schema_version(self) -> None:
        with pytest.raises(ValidationError):
            req(schema_version="2.0")

    def test_rejects_self_and_duplicate_dependency(self) -> None:
        with pytest.raises(ValidationError):
            req(dependency_ids=["t1"])
        with pytest.raises(ValidationError):
            req(dependency_ids=["a", "a"])

    @pytest.mark.parametrize("bad", ["", "-x", "a b", "a/b", "x" * 200])
    def test_rejects_bad_ids(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            req(task_id=bad)

    def test_frozen(self) -> None:
        r = req()
        with pytest.raises(ValidationError):
            r.prompt = "changed"  # type: ignore[misc]


class TestTaskResult:
    def test_null_metrics_stay_null(self) -> None:
        r = TaskResult(
            task_id="t", status=Status.SUCCEEDED, output=TextOutput(text="x"), timing=Timing(queue_ms=0, total_ms=1)
        )
        data = json.loads(r.model_dump_json())
        assert data["usage"]["input_tokens"] is None
        assert data["usage"]["token_count_source"] == "unavailable"
        assert data["timing"]["prefill_ms"] is None
        assert TaskResult.model_validate(data) == r

    def test_success_requires_output_and_no_error(self) -> None:
        with pytest.raises(ValidationError):
            TaskResult(task_id="t", status=Status.SUCCEEDED, timing=Timing(queue_ms=0, total_ms=0))
        with pytest.raises(ValidationError):
            TaskResult(
                task_id="t",
                status=Status.SUCCEEDED,
                output=TextOutput(text="x"),
                timing=Timing(queue_ms=0, total_ms=0),
                error=ErrorInfo(code=ErrorCode.TIMEOUT, retryable=True, safe_message="x"),
            )

    @pytest.mark.parametrize("status", [Status.FAILED, Status.EXPIRED, Status.CANCELLED, Status.BLOCKED])
    def test_failure_states_require_error(self, status: Status) -> None:
        with pytest.raises(ValidationError):
            TaskResult(task_id="t", status=status, timing=Timing(queue_ms=0, total_ms=0))

    def test_escalation_requires_reason(self) -> None:
        with pytest.raises(ValidationError):
            TaskResult(task_id="t", status=Status.NEEDS_ESCALATION, timing=Timing(queue_ms=0, total_ms=0))

    def test_output_discriminator_round_trip(self) -> None:
        ta: TypeAdapter[TaskOutput] = TypeAdapter(TaskOutput)
        p = PatchOutput(diff="--- a\n+++ b\n", expected_hashes={"a.py": H})
        assert ta.validate_json(ta.dump_json(p)) == p
        assert isinstance(ta.validate_python({"kind": "classify", "label": "bug"}), ClassifyOutput)
        with pytest.raises(ValidationError):
            ta.validate_python({"kind": "nope"})


class TestValueObjects:
    def test_evidence_line_order_and_hash(self) -> None:
        Evidence(path="a.py", start_line=1, end_line=1, content_sha256=H)
        with pytest.raises(ValidationError):
            Evidence(path="a.py", start_line=3, end_line=2, content_sha256=H)
        with pytest.raises(ValidationError):
            Evidence(path="a.py", start_line=1, end_line=1, content_sha256="xyz")
        with pytest.raises(ValidationError):
            Evidence(path="/abs.py", start_line=1, end_line=1, content_sha256=H)

    def test_artifact_requires_relative_path(self) -> None:
        Artifact(path="out/r.md", sha256=H, content_type="text/markdown", byte_count=3, kind=ArtifactKind.REPORT)
        with pytest.raises(ValidationError):
            Artifact(path="C:/x", sha256=H, content_type="t", byte_count=1, kind=ArtifactKind.REPORT)

    def test_validation_report_consistency(self) -> None:
        with pytest.raises(ValidationError):
            ValidationReport(passed=True, checks=(ValidationCheck(name="x", passed=False),))

    def test_usage_rejects_negative(self) -> None:
        with pytest.raises(ValidationError):
            Usage(input_tokens=-1)

    def test_cache_key_digest_changes_with_any_field(self) -> None:
        base = CacheKey(
            provider_id="p",
            model_id="m",
            model_digest="d",
            template_version="1",
            params_hash=H,
            context_hash=H,
            schema_hash=H,
            validation_version="1",
        )
        variants = [
            base.model_copy(update={f: "x" if f != "params_hash" else "1" * 64})
            for f in (
                "provider_id",
                "model_id",
                "model_digest",
                "template_version",
                "params_hash",
                "validation_version",
            )
        ]
        digests = {base.digest(), *(v.digest() for v in variants)}
        assert len(digests) == 1 + len(variants)


class TestBatch:
    def test_size_limits(self) -> None:
        with pytest.raises(ValidationError):
            BatchRequest(batch_id="b", tasks=())
        many = tuple(req(task_id=f"t{i}") for i in range(65))
        with pytest.raises(ValidationError):
            BatchRequest(batch_id="b", tasks=many)


class TestStatusMachine:
    def test_terminal_states_have_no_exits(self) -> None:
        for s in TERMINAL_STATUSES:
            assert STATUS_TRANSITIONS[s] == frozenset()
            assert s.terminal

    def test_every_status_has_transition_entry(self) -> None:
        assert set(STATUS_TRANSITIONS) == set(Status)

    def test_queued_cannot_jump_to_succeeded(self) -> None:
        assert Status.SUCCEEDED not in STATUS_TRANSITIONS[Status.QUEUED]

    def test_every_task_type_has_expected_output(self) -> None:
        assert set(EXPECTED_OUTPUT_KIND) == set(TaskType)


class TestErrors:
    def test_round_trip_and_default_retryable(self) -> None:
        e = DelegateError(ErrorCode.OVERLOADED, "busy")
        assert e.retryable is True
        info = e.to_info()
        e2 = DelegateError.from_info(info)
        assert (e2.code, e2.retryable, e2.safe_message) == (e.code, e.retryable, e.safe_message)
        assert DelegateError(ErrorCode.ACCESS_DENIED, "no").retryable is False
        assert DelegateError(ErrorCode.PROVIDER_ERROR, "404", retryable=False).retryable is False

    def test_safe_message_is_bounded(self) -> None:
        assert len(DelegateError(ErrorCode.BAD_OUTPUT, "x" * 5000).to_info().safe_message) == 2000


@given(st.lists(st.from_regex(r"[a-z][a-z0-9_]{0,8}", fullmatch=True), min_size=1, max_size=4))
def test_relative_paths_property(parts: list[str]) -> None:
    p = "/".join(parts)
    assert req(relative_paths=[p]).relative_paths == (p,)
