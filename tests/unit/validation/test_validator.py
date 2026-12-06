"""OutputValidator: kind, emptiness, schema, evidence, patch safety and trusted profile execution."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any

import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    CancellationToken,
    ClassifyOutput,
    CodeOutput,
    ContextBundle,
    DelegateError,
    ErrorCode,
    Evidence,
    ExplanationOutput,
    ExtractOutput,
    Finding,
    LogAnalysisOutput,
    LogCluster,
    PatchOutput,
    ReviewOutput,
    Severity,
    SummaryOutput,
    TaskOutput,
    TaskRequest,
    TaskType,
    TextOutput,
    ValidationProfileSpec,
    ValidationReport,
    Validator,
    WorkspaceSpec,
)
from multi_agent_delegate.validation.validator import OutputValidator

APP = b"def add(a, b):\n    return a + b\n"
APP_SHA = hashlib.sha256(APP).hexdigest()
GOOD_DIFF = (
    "--- a/src/app.py\n+++ b/src/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a + b\n+    return b + a\n"
)
CHECK_SCRIPT = (
    "import pathlib, sys; t = pathlib.Path('src/app.py').read_text(); "
    "print('cwd=' + str(pathlib.Path.cwd())); sys.exit(0 if 'b + a' in t else 1)"
)
PROFILES = (
    ValidationProfileSpec(name="check", argv=(sys.executable, "-c", CHECK_SCRIPT)),
    ValidationProfileSpec(name="fails", argv=(sys.executable, "-c", "import sys; print('1 failed'); sys.exit(1)")),
    ValidationProfileSpec(name="slow", argv=(sys.executable, "-c", "import time; time.sleep(60)"), timeout_s=60),
)


def ev(path: str = "src/app.py", start: int = 1, end: int = 2, sha: str = APP_SHA) -> Evidence:
    return Evidence(path=path, start_line=start, end_line=end, content_sha256=sha)


CONTEXT = ContextBundle(content="...", evidence=(ev(),), estimated_tokens=10, file_hashes={"src/app.py": APP_SHA})


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for name in ("trusted", "untrusted"):
        root = tmp_path / name
        (root / "src").mkdir(parents=True)
        (root / "src/app.py").write_bytes(APP)
        (root / ".env").write_bytes(b"K=v\n")
        out[name] = root
    (tmp_path / "tmp").mkdir()
    return out


@pytest.fixture
def validator(roots: dict[str, Path], tmp_path: Path) -> OutputValidator:
    config = AppConfig(
        workspaces=(
            WorkspaceSpec(id="trusted", root=str(roots["trusted"]), trusted=True),
            WorkspaceSpec(id="untrusted", root=str(roots["untrusted"])),
            WorkspaceSpec(id="broken", root="/nowhere"),
        ),
        validation_profiles=PROFILES,
    )

    def resolve(ws_id: str) -> Path:
        if ws_id == "broken":
            raise DelegateError(ErrorCode.ACCESS_DENIED, "workspace root unavailable")
        return roots[ws_id]

    return OutputValidator(config, resolve, temp_parent=tmp_path / "tmp")


def req(task_type: TaskType, ws: str = "trusted", **kw: Any) -> TaskRequest:
    return TaskRequest(task_id="t", task_type=task_type, prompt="p", workspace_id=ws, **kw)


async def run(
    v: OutputValidator, request: TaskRequest, out: TaskOutput, context: ContextBundle = CONTEXT
) -> ValidationReport:
    return await v.validate(request, out, context, CancellationToken())


def failing(report: ValidationReport) -> dict[str, str]:
    return {c.name: c.detail for c in report.checks if not c.passed}


def test_implements_protocol(validator: OutputValidator) -> None:
    assert isinstance(validator, Validator)


class TestBasics:
    async def test_kind_mismatch_is_repairable(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.REVIEW_CODE), SummaryOutput(summary="x"))
        assert not r.passed
        assert r.repairable
        assert set(failing(r)) == {"output_kind"}

    @pytest.mark.parametrize(
        ("task_type", "out"),
        [
            (TaskType.SUMMARIZE, SummaryOutput(summary="  ")),
            (TaskType.CLASSIFY, ClassifyOutput(label="")),
            (TaskType.EXPLAIN_CODE, ExplanationOutput(explanation="\n")),
            (TaskType.GENERATE_CODE, CodeOutput(code="")),
            (TaskType.CUSTOM, TextOutput(text="")),
            (TaskType.PROPOSE_PATCH, PatchOutput(diff=" ")),
            (TaskType.REVIEW_CODE, ReviewOutput()),
            (TaskType.ANALYZE_LOGS, LogAnalysisOutput()),
        ],
    )
    async def test_empty_outputs_fail_repairably(
        self, validator: OutputValidator, task_type: TaskType, out: TaskOutput
    ) -> None:
        r = await run(validator, req(task_type), out)
        assert not r.passed
        assert "non_empty" in failing(r)
        assert r.repairable

    @pytest.mark.parametrize(
        ("task_type", "out"),
        [
            (TaskType.SUMMARIZE, SummaryOutput(summary="adds")),
            (TaskType.CLASSIFY, ClassifyOutput(label="bug")),
            (TaskType.EXPLAIN_CODE, ExplanationOutput(explanation="adds two numbers")),
            (TaskType.GENERATE_CODE, CodeOutput(code="x = 1")),
            (TaskType.CUSTOM, TextOutput(text="hi")),
            (TaskType.REVIEW_CODE, ReviewOutput(summary="no issues found")),
            (TaskType.ANALYZE_LOGS, LogAnalysisOutput(summary="no failures")),
            (TaskType.EXTRACT, ExtractOutput(data={})),
        ],
    )
    async def test_valid_outputs_pass(self, validator: OutputValidator, task_type: TaskType, out: TaskOutput) -> None:
        r = await run(validator, req(task_type), out)
        assert r.passed, r.checks
        assert not r.repairable
        assert r.validator_version

    async def test_precancelled(self, validator: OutputValidator) -> None:
        token = CancellationToken()
        token.cancel()
        with pytest.raises(DelegateError) as ei:
            await validator.validate(req(TaskType.SUMMARIZE), SummaryOutput(summary="x"), CONTEXT, token)
        assert ei.value.code is ErrorCode.CANCELLED

    async def test_profile_ignored_for_non_patch(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.SUMMARIZE, validation_profile="fails"), SummaryOutput(summary="x"))
        assert r.passed


class TestExtract:
    SCHEMA: dict[str, Any] = {  # noqa: RUF012
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 0}},
        "required": ["n"],
        "additionalProperties": False,
    }

    async def test_schema_pass(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.EXTRACT, output_schema=self.SCHEMA), ExtractOutput(data={"n": 3}))
        assert r.passed

    async def test_schema_violation_is_repairable(self, validator: OutputValidator) -> None:
        r = await run(
            validator, req(TaskType.EXTRACT, output_schema=self.SCHEMA), ExtractOutput(data={"n": -1, "x": 1})
        )
        assert not r.passed
        assert r.repairable
        assert "below minimum" in failing(r)["output_schema"]

    async def test_unsupported_schema_is_not_repairable(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.EXTRACT, output_schema={"anyOf": []}), ExtractOutput(data={}))
        assert not r.passed
        assert not r.repairable
        assert "output_schema_supported" in failing(r)


class TestEvidence:
    async def test_grounded_review_passes(self, validator: OutputValidator) -> None:
        out = ReviewOutput(findings=(Finding(severity=Severity.LOW, title="t", detail="d", evidence=(ev(),)),))
        assert (await run(validator, req(TaskType.REVIEW_CODE), out)).passed

    @pytest.mark.parametrize(
        ("evidence", "fragment"),
        [
            (ev(sha="0" * 64), "content_sha256 does not match"),
            (ev(end=3), "line range outside"),
            (ev(path="src/other.py"), "not in the supplied context"),
        ],
    )
    async def test_ungrounded_review_fails(self, validator: OutputValidator, evidence: Evidence, fragment: str) -> None:
        out = ReviewOutput(
            findings=(Finding(severity=Severity.HIGH, title="t", detail="d", evidence=(evidence,), uncertainty="low"),)
        )
        r = await run(validator, req(TaskType.REVIEW_CODE), out)
        assert not r.passed
        assert fragment in failing(r)["evidence_grounded"]

    async def test_confidence_is_not_proof(self, validator: OutputValidator) -> None:
        out = ReviewOutput(findings=(Finding(severity=Severity.CRITICAL, title="t", detail="d", uncertainty="low"),))
        r = await run(validator, req(TaskType.REVIEW_CODE), out)
        assert "evidence_present" in failing(r)

    async def test_log_clusters(self, validator: OutputValidator) -> None:
        good = LogAnalysisOutput(clusters=(LogCluster(signature="E1", count=2, explanation="x", evidence=(ev(),)),))
        assert (await run(validator, req(TaskType.ANALYZE_LOGS), good)).passed
        bad = LogAnalysisOutput(clusters=(LogCluster(signature=" ", count=1, explanation="x"),))
        r = await run(validator, req(TaskType.ANALYZE_LOGS), bad)
        assert {"non_empty", "evidence_present"} <= set(failing(r))

    async def test_backslash_paths_and_many_problems(self, validator: OutputValidator) -> None:
        ok = ReviewOutput(
            findings=(Finding(severity=Severity.LOW, title="t", detail="d", evidence=(ev(path="src\\app.py"),)),)
        )
        assert (await run(validator, req(TaskType.REVIEW_CODE), ok)).passed
        many = ReviewOutput(
            findings=tuple(
                Finding(severity=Severity.LOW, title="", detail="d", evidence=(ev(path=f"x{i}.py"),)) for i in range(15)
            )
        )
        r = await run(validator, req(TaskType.REVIEW_CODE), many)
        assert "+5 more" in failing(r)["evidence_grounded"]


class TestPatches:
    async def test_safe_patch_without_profile(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.PROPOSE_PATCH), PatchOutput(diff=GOOD_DIFF))
        assert r.passed, r.checks

    async def test_generate_tests_new_file(self, validator: OutputValidator) -> None:
        diff = "--- /dev/null\n+++ b/tests/test_app.py\n@@ -0,0 +1,2 @@\n+def test_x():\n+    assert True\n"
        r = await run(validator, req(TaskType.GENERATE_TESTS), PatchOutput(diff=diff))
        assert r.passed, r.checks

    async def test_forbidden_path_not_repairable(self, validator: OutputValidator) -> None:
        diff = "--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-K=v\n+K=evil\n"
        r = await run(validator, req(TaskType.PROPOSE_PATCH), PatchOutput(diff=diff))
        assert not r.passed
        assert not r.repairable
        assert "patch_forbidden" in failing(r)

    async def test_malformed_diff_repairable(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.PROPOSE_PATCH), PatchOutput(diff="this is not a diff"))
        assert set(failing(r)) == {"patch_parse"}
        assert r.repairable

    async def test_stale_hash_not_repairable(self, validator: OutputValidator) -> None:
        out = PatchOutput(diff=GOOD_DIFF, expected_hashes={"src/app.py": "1" * 64})
        r = await run(validator, req(TaskType.PROPOSE_PATCH), out)
        assert set(failing(r)) == {"patch_base_hashes"}
        assert not r.repairable

    async def test_workspace_problems(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.PROPOSE_PATCH, ws="unknown"), PatchOutput(diff=GOOD_DIFF))
        assert "workspace" in failing(r)
        r = await run(validator, req(TaskType.PROPOSE_PATCH, ws="broken"), PatchOutput(diff=GOOD_DIFF))
        assert failing(r)["workspace"] == "workspace root unavailable"

    async def test_unknown_profile(self, validator: OutputValidator) -> None:
        r = await run(validator, req(TaskType.PROPOSE_PATCH, validation_profile="nope"), PatchOutput(diff=GOOD_DIFF))
        assert "validation_profile" in failing(r)
        assert not r.repairable

    async def test_untrusted_workspace_never_executes(self, validator: OutputValidator, roots: dict[str, Path]) -> None:
        request = req(TaskType.PROPOSE_PATCH, ws="untrusted", validation_profile="check")
        before = tree(roots["untrusted"])
        r = await run(validator, request, PatchOutput(diff=GOOD_DIFF))
        assert not r.passed
        assert not r.repairable
        assert "not trusted" in failing(r)["workspace_trusted"]
        assert not any(c.name.startswith("profile:") for c in r.checks)
        assert tree(roots["untrusted"]) == before

    async def test_trusted_profile_passes_on_patched_copy(
        self, validator: OutputValidator, roots: dict[str, Path], tmp_path: Path
    ) -> None:
        before = tree(roots["trusted"])
        r = await run(validator, req(TaskType.PROPOSE_PATCH, validation_profile="check"), PatchOutput(diff=GOOD_DIFF))
        assert r.passed, r.checks
        profile_check = next(c for c in r.checks if c.name == "profile:check")
        assert profile_check.exit_code == 0
        assert "cwd=<workspace-copy>" in profile_check.detail
        assert tree(roots["trusted"]) == before  # original never modified
        assert list((tmp_path / "tmp").iterdir()) == []  # temp copy removed

    async def test_failing_tests_not_repairable(self, validator: OutputValidator, tmp_path: Path) -> None:
        r = await run(validator, req(TaskType.PROPOSE_PATCH, validation_profile="fails"), PatchOutput(diff=GOOD_DIFF))
        assert not r.passed
        assert not r.repairable
        check = next(c for c in r.checks if c.name == "profile:fails")
        assert check.exit_code == 1
        assert "1 failed" in check.detail
        assert list((tmp_path / "tmp").iterdir()) == []

    async def test_patch_that_does_not_apply(self, validator: OutputValidator) -> None:
        diff = "--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-def sub(a, b):\n+def mul(a, b):\n"
        r = await run(validator, req(TaskType.PROPOSE_PATCH, validation_profile="check"), PatchOutput(diff=diff))
        # Caught statically by the in-memory dry run, before any temp copy is made or profile runs.
        assert set(failing(r)) == {"patch_applies"}
        assert not r.repairable

    async def test_cancellation_during_profile_cleans_up(
        self, validator: OutputValidator, roots: dict[str, Path], tmp_path: Path
    ) -> None:
        token = CancellationToken()
        task = asyncio.create_task(
            validator.validate(
                req(TaskType.PROPOSE_PATCH, validation_profile="slow"), PatchOutput(diff=GOOD_DIFF), CONTEXT, token
            )
        )
        for _ in range(200):
            await asyncio.sleep(0.05)
            if any((tmp_path / "tmp").iterdir()):
                break
        await asyncio.sleep(0.5)
        token.cancel()
        with pytest.raises(DelegateError) as ei:
            await task
        assert ei.value.code is ErrorCode.CANCELLED
        assert list((tmp_path / "tmp").iterdir()) == []
        assert (roots["trusted"] / "src/app.py").read_bytes() == APP
