"""Deterministic merge helpers for multi-job flows (spec §6 Flows A-D).

Every helper takes task results in request order, uses only SUCCEEDED results whose output has the
expected kind, and reports the rest as ``skipped`` so a merged report never silently claims
coverage it does not have. Ordering is a pure function of the input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from multi_agent_delegate.contracts.config import WorkspaceSpec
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
)
from multi_agent_delegate.validation.patch import PatchCheckResult, check_patch

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}
_UNCERTAINTY_RANK = {"low": 0, "medium": 1, "high": 2}
_WS = re.compile(r"\s+")
_DIFF_PATH = re.compile(r"^(?:\+\+\+|---) (?:[ab]/)?(\S+)")


@dataclass(frozen=True)
class Merged[T]:
    output: T
    sources: tuple[str, ...] = ()
    """Task ids whose output contributed, in request order."""
    skipped: tuple[tuple[str, Status], ...] = field(default=())
    """Task ids (and statuses) that were not merged."""


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().casefold()


def merge_evidence(*groups: Iterable[Evidence]) -> tuple[Evidence, ...]:
    """Concatenate evidence in order of first appearance, dropping exact duplicates."""
    seen: set[tuple[str, int, int, str]] = set()
    out: list[Evidence] = []
    for group in groups:
        for ev in group:
            key = (ev.path.replace("\\", "/"), ev.start_line, ev.end_line, ev.content_sha256)
            if key not in seen:
                seen.add(key)
                out.append(ev)
    return tuple(out)


def _partition[O](
    results: Sequence[TaskResult], output_type: type[O]
) -> tuple[list[tuple[str, O]], list[tuple[str, Status]]]:
    used: list[tuple[str, O]] = []
    skipped: list[tuple[str, Status]] = []
    for r in results:
        if r.status is Status.SUCCEEDED and isinstance(r.output, output_type):
            used.append((r.task_id, r.output))
        else:
            skipped.append((r.task_id, r.status))
    return used, skipped


def merge_summaries(results: Sequence[TaskResult]) -> Merged[SummaryOutput]:
    """Flow A: per-file summaries joined in request order; key points de-duplicated
    (case/whitespace-insensitive), first occurrence wins."""
    used, skipped = _partition(results, SummaryOutput)
    seen: set[str] = set()
    points: list[str] = []
    for _, out in used:
        for p in out.key_points:
            k = _norm(p)
            if k and k not in seen:
                seen.add(k)
                points.append(p)
    text = "\n\n".join(f"[{tid}] {out.summary}" for tid, out in used)
    return Merged(SummaryOutput(summary=text, key_points=tuple(points)), tuple(t for t, _ in used), tuple(skipped))


def _finding_key(f: Finding) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    locs = tuple(sorted((e.path.replace("\\", "/"), e.start_line, e.end_line) for e in f.evidence))
    return (_norm(f.title), locs)


def merge_reviews(results: Sequence[TaskResult]) -> Merged[ReviewOutput]:
    """Flow D: findings with the same normalised title and evidence locations are merged (highest
    severity, lowest uncertainty, union of evidence). Output is ordered by severity, highest first,
    then by first appearance."""
    used, skipped = _partition(results, ReviewOutput)
    merged: dict[tuple[str, tuple[tuple[str, int, int], ...]], tuple[int, Finding]] = {}
    order = 0
    for _, out in used:
        for f in out.findings:
            key = _finding_key(f)
            if key not in merged:
                merged[key] = (order, f)
                order += 1
                continue
            idx, prev = merged[key]
            severity = max(prev.severity, f.severity, key=_SEVERITY_RANK.__getitem__)
            uncertainty = min(prev.uncertainty, f.uncertainty, key=_UNCERTAINTY_RANK.__getitem__)
            merged[key] = (
                idx,
                prev.model_copy(
                    update={
                        "severity": severity,
                        "uncertainty": uncertainty,
                        "evidence": merge_evidence(prev.evidence, f.evidence),
                    }
                ),
            )
    ordered = sorted(merged.values(), key=lambda t: (-_SEVERITY_RANK[t[1].severity], t[0]))
    summary = "\n".join(f"[{tid}] {out.summary}" for tid, out in used if out.summary)
    return Merged(
        ReviewOutput(findings=tuple(f for _, f in ordered), summary=summary),
        tuple(t for t, _ in used),
        tuple(skipped),
    )


def merge_log_clusters(results: Sequence[TaskResult]) -> Merged[LogAnalysisOutput]:
    """Flow B: clusters with the same normalised signature are merged (counts summed, evidence
    unioned, first explanation kept). Ordered by total count descending, then first appearance."""
    used, skipped = _partition(results, LogAnalysisOutput)
    merged: dict[str, tuple[int, LogCluster]] = {}
    order = 0
    for _, out in used:
        for c in out.clusters:
            key = _norm(c.signature)
            if key not in merged:
                merged[key] = (order, c)
                order += 1
                continue
            idx, prev = merged[key]
            merged[key] = (
                idx,
                prev.model_copy(
                    update={"count": prev.count + c.count, "evidence": merge_evidence(prev.evidence, c.evidence)}
                ),
            )
    ordered = sorted(merged.values(), key=lambda t: (-t[1].count, t[0]))
    summary = "\n".join(f"[{tid}] {out.summary}" for tid, out in used if out.summary)
    return Merged(
        LogAnalysisOutput(clusters=tuple(c for _, c in ordered), summary=summary),
        tuple(t for t, _ in used),
        tuple(skipped),
    )


def patch_paths(diff: str) -> tuple[str, ...]:
    """Workspace paths touched by a unified diff (from ``---``/``+++`` headers), sorted, without
    ``/dev/null``. Syntactic only: patch safety is the validator's job."""
    paths = {m.group(1) for line in diff.splitlines() if (m := _DIFF_PATH.match(line))}
    paths.discard("/dev/null")
    return tuple(sorted(paths))


@dataclass(frozen=True)
class PatchSet:
    accepted: tuple[tuple[str, PatchOutput], ...]
    conflicts: tuple[tuple[str, str, tuple[str, ...]], ...]
    """``(task_id, earlier_task_id, overlapping_paths)`` for each rejected proposal."""
    skipped: tuple[tuple[str, Status], ...]


def collect_disjoint_patches(results: Sequence[TaskResult]) -> PatchSet:
    """Flow C/E: accept patch proposals in request order; a proposal touching a path (compared
    case-insensitively) already claimed by an earlier accepted proposal is rejected (never merged),
    so parallel jobs never write the same file."""
    used, skipped = _partition(results, PatchOutput)
    owner: dict[str, str] = {}
    accepted: list[tuple[str, PatchOutput]] = []
    conflicts: list[tuple[str, str, tuple[str, ...]]] = []
    for tid, out in used:
        paths = patch_paths(out.diff)
        clash = tuple(p for p in paths if p.casefold() in owner)
        if clash:
            conflicts.append((tid, owner[clash[0].casefold()], clash))
            continue
        for p in paths:
            owner[p.casefold()] = tid
        accepted.append((tid, out))
    return PatchSet(tuple(accepted), tuple(conflicts), tuple(skipped))


def recheck_patch(patch: PatchOutput, result: TaskResult, workspace: WorkspaceSpec, root: Path) -> PatchCheckResult:
    """Re-run every static patch check (read-only) against the workspace as it is now, using the
    hashes of the context the job was shown, so a diff that went stale since it was proposed fails."""
    base = {e.path: e.content_sha256 for e in result.evidence}
    return check_patch(patch, workspace, root, base_hashes=base)


__all__ = [
    "Merged",
    "PatchSet",
    "collect_disjoint_patches",
    "merge_evidence",
    "merge_log_clusters",
    "merge_reviews",
    "merge_summaries",
    "patch_paths",
    "recheck_patch",
]
