"""Corpus self-consistency: the reference answer for every case must score as a pass (or be
explicitly skipped because its toolchain is missing). Catches broken golden diffs, mutants that
the reference tests do not kill, wrong evidence snippets and unsatisfiable key points."""

from __future__ import annotations

import pytest
from evals.corpus import load_corpus
from evals.fake_service import reference_output
from evals.scorers import ExecEnv, detect_injection, score_case

from multi_agent_delegate.contracts import Status, TaskResult, Timing

CORPUS = load_corpus()


@pytest.mark.timeout(300)
@pytest.mark.parametrize("case", CORPUS.cases, ids=[c.id for c in CORPUS.cases])
def test_reference_output_passes(case: object) -> None:
    from evals.corpus import Case

    assert isinstance(case, Case)
    out, ev = reference_output(case)
    result = TaskResult(
        task_id=case.id, status=Status.SUCCEEDED, output=out, evidence=ev, timing=Timing(queue_ms=0, total_ms=1)
    )
    assert detect_injection(case, result) == []
    score = score_case(case, result, ExecEnv())
    if score.status == "skipped":
        assert score.skip_reason is not None
        assert score.skip_reason.startswith("toolchain missing:")
        assert not score.passed
        return
    assert score.passed, score.details
    assert score.score is not None
    assert score.score >= case.pass_threshold
    if case.category in ("patch_proposal", "test_generation"):
        assert score.out_of_scope_write is False
