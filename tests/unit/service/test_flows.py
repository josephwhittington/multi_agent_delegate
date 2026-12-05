from __future__ import annotations

from typing import Any

from multi_agent_delegate.contracts.errors import ErrorCode, ErrorInfo
from multi_agent_delegate.contracts.models import (
    Evidence,
    Finding,
    LogAnalysisOutput,
    LogCluster,
    PatchOutput,
    ReviewOutput,
    Severity,
    Status,
    SummaryOutput,
    TaskResult,
    Timing,
)
from multi_agent_delegate.service.flows import (
    collect_disjoint_patches,
    merge_evidence,
    merge_log_clusters,
    merge_reviews,
    merge_summaries,
    patch_paths,
)

H1, H2 = "1" * 64, "2" * 64


def ev(path: str, s: int, e: int, h: str = H1) -> Evidence:
    return Evidence(path=path, start_line=s, end_line=e, content_sha256=h)


def ok(tid: str, output: Any) -> TaskResult:
    return TaskResult(task_id=tid, status=Status.SUCCEEDED, output=output, timing=Timing(queue_ms=0, total_ms=0))


def failed(tid: str) -> TaskResult:
    return TaskResult(
        task_id=tid,
        status=Status.FAILED,
        timing=Timing(queue_ms=0, total_ms=0),
        error=ErrorInfo(code=ErrorCode.TIMEOUT, retryable=True, safe_message="t"),
    )


def test_merge_evidence_orders_by_first_appearance_and_dedupes() -> None:
    a, b, c = ev("x.py", 1, 2), ev("y.py", 3, 4), ev("x.py", 1, 2, H2)
    assert merge_evidence([b, a], [a, c], [b]) == (b, a, c)
    assert merge_evidence([ev("d\\x.py", 1, 1)], [ev("d/x.py", 1, 1)]) == (ev("d\\x.py", 1, 1),)


def test_merge_summaries_flow_a() -> None:
    results = [
        ok("a", SummaryOutput(summary="A", key_points=("Pure function", "fast"))),
        failed("b"),
        ok("c", SummaryOutput(summary="C", key_points=("pure  FUNCTION", "new"))),
    ]
    m = merge_summaries(results)
    assert m.output.summary == "[a] A\n\n[c] C"
    assert m.output.key_points == ("Pure function", "fast", "new")
    assert m.sources == ("a", "c")
    assert m.skipped == (("b", Status.FAILED),)
    assert merge_summaries(list(reversed(results))).output.summary == "[c] C\n\n[a] A"


def test_merge_reviews_flow_d() -> None:
    f1 = Finding(
        severity=Severity.LOW, title="Unused import", detail="d", evidence=(ev("a.py", 1, 1),), uncertainty="high"
    )
    f1_dup = Finding(
        severity=Severity.HIGH, title="unused  import", detail="d2", evidence=(ev("a.py", 1, 1),), uncertainty="low"
    )
    f2 = Finding(severity=Severity.MEDIUM, title="Race", detail="d", evidence=(ev("b.py", 5, 9),))
    f3 = Finding(severity=Severity.MEDIUM, title="Leak", detail="d")
    m = merge_reviews(
        [ok("a", ReviewOutput(findings=(f1, f2), summary="first")), ok("b", ReviewOutput(findings=(f1_dup, f3)))]
    )
    titles = [(f.title, f.severity, f.uncertainty) for f in m.output.findings]
    assert titles == [
        ("Unused import", Severity.HIGH, "low"),
        ("Race", Severity.MEDIUM, "medium"),
        ("Leak", Severity.MEDIUM, "medium"),
    ]
    assert m.output.summary == "[a] first"
    # same title, different location => distinct finding
    other_loc = f1.model_copy(update={"evidence": (ev("z.py", 1, 1),)})
    assert len(merge_reviews([ok("a", ReviewOutput(findings=(f1, other_loc)))]).output.findings) == 2
    # wrong output kind is skipped, not merged
    assert merge_reviews([ok("s", SummaryOutput(summary="x"))]).skipped == (("s", Status.SUCCEEDED),)


def test_merge_log_clusters_flow_b() -> None:
    c1 = LogCluster(signature="Timeout  connecting", count=2, explanation="e1", evidence=(ev("l.log", 1, 1),))
    c1b = LogCluster(signature="timeout connecting", count=5, explanation="e2", evidence=(ev("l.log", 9, 9),))
    c2 = LogCluster(signature="OOM", count=4, explanation="e3")
    m = merge_log_clusters(
        [ok("a", LogAnalysisOutput(clusters=(c1, c2), summary="s")), ok("b", LogAnalysisOutput(clusters=(c1b,)))]
    )
    got = [(c.signature, c.count, c.explanation, len(c.evidence)) for c in m.output.clusters]
    assert got == [("Timeout  connecting", 7, "e1", 2), ("OOM", 4, "e3", 0)]
    assert m.output.summary == "[a] s"


def test_patch_paths() -> None:
    diff = "--- a/src/x.py\n+++ b/src/x.py\n@@\n--- /dev/null\n+++ b/new.py\n"
    assert patch_paths(diff) == ("new.py", "src/x.py")


def test_collect_disjoint_patches_flow_c() -> None:
    p1 = PatchOutput(diff="--- a/a.py\n+++ b/a.py\n")
    p2 = PatchOutput(diff="--- a/b.py\n+++ b/b.py\n")
    p3 = PatchOutput(diff="--- a/a.py\n+++ b/a.py\n--- a/c.py\n+++ b/c.py\n")
    res = collect_disjoint_patches([ok("t1", p1), ok("t2", p2), ok("t3", p3), failed("t4")])
    assert [t for t, _ in res.accepted] == ["t1", "t2"]
    assert res.conflicts == (("t3", "t1", ("a.py",)),)
    assert res.skipped == (("t4", Status.FAILED),)
