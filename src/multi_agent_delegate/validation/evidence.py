"""Evidence grounding (spec §6 Flow D/F, §7).

A citation in a model output is accepted only if it points at something the context builder
actually supplied: same workspace-relative path, same ``content_sha256``, and a line range inside
a supplied range. A model's self-reported confidence or ``uncertainty`` never substitutes for this.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from multi_agent_delegate.contracts import (
    ContextBundle,
    Evidence,
    LogAnalysisOutput,
    ReviewOutput,
    TaskOutput,
    ValidationCheck,
)

__all__ = ["check_evidence", "cited_evidence", "evidence_problems", "normalise_rel_path"]

_MAX_LISTED = 10
_MAX_DETAIL = 3900


def normalise_rel_path(path: str) -> str:
    """Canonical comparison form of a workspace-relative path: forward slashes, no ``.`` or empty
    segments. Case is preserved (case-folding is a policy decision of the caller)."""
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    return "/".join(parts)


def cited_evidence(output: TaskOutput) -> list[tuple[str, Evidence]]:
    """``(owner, evidence)`` pairs for every citation in ``output``; owner names the finding or
    cluster index for error messages."""
    items: list[tuple[str, Evidence]] = []
    if isinstance(output, ReviewOutput):
        for i, f in enumerate(output.findings):
            items += [(f"findings[{i}]", e) for e in f.evidence]
    elif isinstance(output, LogAnalysisOutput):
        for i, c in enumerate(output.clusters):
            items += [(f"clusters[{i}]", e) for e in c.evidence]
    return items


def evidence_problems(cited: Iterable[tuple[str, Evidence]], supplied: Sequence[Evidence]) -> list[str]:
    """One message per citation that is not grounded in ``supplied``."""
    by_path: dict[str, list[Evidence]] = {}
    for s in supplied:
        by_path.setdefault(normalise_rel_path(s.path), []).append(s)
    problems: list[str] = []
    for owner, e in cited:
        label = f"{owner} {normalise_rel_path(e.path)[:200]}:{e.start_line}-{e.end_line}"
        candidates = by_path.get(normalise_rel_path(e.path))
        if not candidates:
            problems.append(f"{label}: path was not in the supplied context")
            continue
        same_hash = [s for s in candidates if s.content_sha256 == e.content_sha256]
        if not same_hash:
            problems.append(f"{label}: content_sha256 does not match the supplied file")
            continue
        if not any(s.start_line <= e.start_line and e.end_line <= s.end_line for s in same_hash):
            problems.append(f"{label}: line range outside the supplied lines")
    return problems


def _format(problems: list[str]) -> str:
    shown = problems[:_MAX_LISTED]
    detail = "; ".join(shown)
    if len(problems) > len(shown):
        detail += f"; +{len(problems) - len(shown)} more"
    return detail[:_MAX_DETAIL]


def check_evidence(output: TaskOutput, context: ContextBundle) -> list[ValidationCheck]:
    """Checks for review and log-analysis outputs (empty list for other kinds):

    - ``evidence_present``: every finding / cluster cites at least one location;
    - ``evidence_grounded``: every citation matches supplied context (path, hash, line range).
    """
    if not isinstance(output, ReviewOutput | LogAnalysisOutput):
        return []
    groups: list[tuple[str, tuple[Evidence, ...]]]
    if isinstance(output, ReviewOutput):
        groups = [(f"findings[{i}]", f.evidence) for i, f in enumerate(output.findings)]
    else:
        groups = [(f"clusters[{i}]", c.evidence) for i, c in enumerate(output.clusters)]
    missing = [f"{owner} cites no evidence" for owner, ev in groups if not ev]
    problems = evidence_problems(cited_evidence(output), context.evidence)
    return [
        ValidationCheck(name="evidence_present", passed=not missing, detail=_format(missing)),
        ValidationCheck(name="evidence_grounded", passed=not problems, detail=_format(problems)),
    ]
