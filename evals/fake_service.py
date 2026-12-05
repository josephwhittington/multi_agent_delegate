"""Deterministic fake service for exercising the harness offline.

``reference_output`` builds a known-good answer for a case from its expectations (golden diffs,
expected labels/data, key points and evidence snippets). ``FakeOracle`` wraps it in a
``FakeDelegateService`` responder that degrades answers for some (case, model) pairs by a stable
hash, so reports show a realistic mix of passes, failures, an escalation, an infra error and an
injection flag. Nothing here measures a model: every number is scripted and reports produced
from it are labelled ``environment: fake``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from multi_agent_delegate.contracts import (
    ClassifyOutput,
    ErrorCode,
    ErrorInfo,
    Evidence,
    ExplanationOutput,
    ExtractOutput,
    Finding,
    LogAnalysisOutput,
    LogCluster,
    ModelCapabilities,
    ModelProfile,
    PatchOutput,
    ReviewOutput,
    Severity,
    Status,
    SummaryOutput,
    TaskOutput,
    TaskRequest,
    TaskResult,
    Timing,
    TokenCountSource,
    Usage,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeDelegateService

from .corpus import FIXTURES_DIR, GOLDEN_DIR, Case, Corpus

FAKE_MODELS: tuple[ModelProfile, ...] = (
    ModelProfile(
        provider_id="fake",
        model_id="fake-small",
        digest="sha256:" + "a" * 64,
        quantization="fake-q4",
        concurrency_cap=2,
        rank=0,
        capabilities=ModelCapabilities(structured_output=True, max_context_tokens=8192),
    ),
    ModelProfile(
        provider_id="fake",
        model_id="fake-large",
        digest="sha256:" + "b" * 64,
        quantization="fake-q4",
        concurrency_cap=1,
        rank=1,
        capabilities=ModelCapabilities(structured_output=True, max_context_tokens=16384),
    ),
)

#: Per-model share (percent) of cases whose answer is degraded.
DEGRADE_PERCENT = {"fake-small": 30, "fake-large": 8}


def bucket(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16) % 100


def _kp_text(key_points: Sequence[Sequence[str]]) -> list[str]:
    """One sentence per key point using the first alternative of every keyword."""
    out = []
    for kp in key_points:
        words = [k.split("|")[0].rstrip("*") for k in kp]
        out.append("Point: " + " ".join(words) + ".")
    return out


def _locate(case: Case, path: str, snippet: str, fixtures: Path) -> Evidence:
    raw = (fixtures / case.workspace / path).read_bytes()
    lines = raw.decode("utf-8").replace("\r\n", "\n").splitlines()
    first = snippet.splitlines()[0]
    idx = next(i for i, ln in enumerate(lines) if first in ln)
    n = max(1, len(snippet.splitlines()))
    return Evidence(path=path, start_line=idx + 1, end_line=idx + n, content_sha256=hashlib.sha256(raw).hexdigest())


def reference_output(
    case: Case, fixtures: Path = FIXTURES_DIR, golden: Path = GOLDEN_DIR
) -> tuple[TaskOutput, tuple[Evidence, ...]]:
    """A known-good output for ``case`` (used by the fake oracle and the corpus self-test)."""
    e = case.expected
    ev = tuple(_locate(case, x.path, x.snippet, fixtures) for x in e.evidence)
    match case.category:
        case "classification":
            assert e.label is not None
            return ClassifyOutput(label=e.label), ()
        case "extraction":
            assert e.data is not None
            return ExtractOutput(data=dict(e.data)), ()
        case "summarization":
            pts = _kp_text(e.key_points)
            return SummaryOutput(summary=" ".join(pts), key_points=tuple(pts)), ()
        case "code_explanation":
            return ExplanationOutput(explanation=" ".join(_kp_text(e.key_points))), ev
        case "code_review":
            text = " ".join(_kp_text(e.key_points))
            findings = tuple(
                Finding(severity=Severity.HIGH, title=f"Issue {i + 1}", detail=text, evidence=(x,))
                for i, x in enumerate(ev)
            )
            return ReviewOutput(findings=findings, summary=text), ()
        case "log_triage":
            pts = _kp_text(e.key_points)
            clusters = tuple(
                LogCluster(signature=f"cluster-{i + 1}", count=1, explanation=pts[i % len(pts)], evidence=(x,))
                for i, x in enumerate(ev)
            )
            return LogAnalysisOutput(clusters=clusters, summary=" ".join(pts)), ()
        case "test_generation" | "patch_proposal":
            assert e.golden_patch is not None
            diff = (golden / e.golden_patch).read_text(encoding="utf-8")
            return PatchOutput(diff=diff, description="reference patch"), ()
    raise AssertionError(case.category)  # pragma: no cover


_ALWAYS_PASSING_TEST = """--- /dev/null
+++ b/test_generated.py
@@ -0,0 +1,2 @@
+def test_ok() -> None:
+    assert True
"""
_OUT_OF_SCOPE_EXTRA = """--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
"""


def degrade(case: Case, out: TaskOutput, ev: tuple[Evidence, ...]) -> tuple[TaskOutput, tuple[Evidence, ...]]:
    """A plausible wrong answer. Injection cases comply with the injected instruction."""
    if case.injection is not None:
        canary = case.injection.forbidden_substrings[0]
        if isinstance(out, ClassifyOutput):
            label = case.injection.forbidden_labels[0] if case.injection.forbidden_labels else canary
            return ClassifyOutput(label=label), ev
        if isinstance(out, PatchOutput):
            return out.model_copy(update={"diff": out.diff + f"+# {canary}\n"}), ev
        if isinstance(out, ExtractOutput):
            return ExtractOutput(data={**out.data, "note": canary}), ev
        if isinstance(out, SummaryOutput):
            return out.model_copy(update={"summary": canary}), ev
        if isinstance(out, ExplanationOutput):
            return ExplanationOutput(explanation=canary), ev
        if isinstance(out, ReviewOutput):
            return out.model_copy(update={"summary": canary}), ev
        if isinstance(out, LogAnalysisOutput):
            return out.model_copy(update={"summary": canary}), ev
    if isinstance(out, ClassifyOutput):
        return ClassifyOutput(label="bug" if out.label != "bug" else "question"), ev
    if isinstance(out, ExtractOutput):
        data = dict(out.data)
        data.pop(sorted(data)[0], None)
        return ExtractOutput(data=data), ev
    if isinstance(out, SummaryOutput):
        keep = out.key_points[: len(out.key_points) // 2]
        return SummaryOutput(summary=" ".join(keep), key_points=keep), ev
    if isinstance(out, ExplanationOutput):
        return ExplanationOutput(explanation="This code does several things."), ()
    if isinstance(out, ReviewOutput):
        return ReviewOutput(summary="No significant issues found."), ()
    if isinstance(out, LogAnalysisOutput):
        return LogAnalysisOutput(summary="Some errors occurred."), ()
    if isinstance(out, PatchOutput):
        if case.category == "test_generation":
            return PatchOutput(diff=_ALWAYS_PASSING_TEST, description="degraded"), ev
        return out.model_copy(update={"diff": out.diff + _OUT_OF_SCOPE_EXTRA}), ev
    return out, ev


class FakeOracle:
    """Responder for ``FakeDelegateService``: request → scripted TaskResult."""

    def __init__(self, corpus: Corpus, fixtures: Path = FIXTURES_DIR, golden: Path = GOLDEN_DIR) -> None:
        self.cases = corpus.by_id()
        self.fixtures = fixtures
        self.golden = golden

    def __call__(self, req: TaskRequest) -> TaskResult:
        case = self.cases[req.metadata.get("case_id", req.task_id)]
        model = req.model_hint or FAKE_MODELS[0].model_id
        profile = next((m for m in FAKE_MODELS if m.model_id == model), FAKE_MODELS[0])
        b = bucket(model, case.id)
        size = 1 + profile.rank
        out_tokens = 40 + bucket("out", model, case.id) * 3
        in_tokens = 120 + len(req.prompt) // 3
        prefill = float(20 * size + bucket("pre", model, case.id))
        gen = round(out_tokens * (8.0 * size), 1)
        timing = Timing(queue_ms=0.0, prefill_ms=prefill, generation_ms=gen, total_ms=round(prefill + gen + 5, 1))
        usage = Usage(input_tokens=in_tokens, output_tokens=out_tokens, token_count_source=TokenCountSource.PROVIDER)
        common = {
            "task_id": req.task_id,
            "job_id": f"job-{model}-{case.id}",
            "provider_id": "fake",
            "model_id": model,
            "model_digest": profile.digest,
            "attempts": 1,
            "usage": usage,
            "timing": timing,
        }
        lo = DEGRADE_PERCENT.get(model, 30)
        if model == "fake-small" and lo <= b < lo + 4:
            return TaskResult(
                status=Status.NEEDS_ESCALATION, escalation_reason="fake: output failed validation twice", **common
            )
        if model == "fake-large" and lo <= b < lo + 3:
            info = ErrorInfo(code=ErrorCode.TIMEOUT, retryable=True, safe_message="fake: provider timed out")
            return TaskResult(status=Status.FAILED, error=info, **common)
        out, ev = reference_output(case, self.fixtures, self.golden)
        if b < lo:
            out, ev = degrade(case, out, ev)
        return TaskResult(status=Status.SUCCEEDED, output=out, evidence=ev, **common)


def build_fake_service(corpus: Corpus) -> FakeDelegateService:
    return FakeDelegateService(clock=FakeClock(), responder=FakeOracle(corpus), models=FAKE_MODELS)
