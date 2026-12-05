"""``contracts.Validator`` implementation (spec §6 Flows E/F, §7).

Order of checks (each produces ``ValidationCheck`` entries; later stages are skipped when an
earlier, blocking stage fails):

1. ``output_kind``: candidate kind equals ``EXPECTED_OUTPUT_KIND[task_type]``.
2. ``non_empty``: the payload fields a task type needs are not blank.
3. extract: ``output_schema_supported`` + ``output_schema`` (JSON Schema subset).
4. review / log analysis: ``evidence_present`` + ``evidence_grounded``.
5. patch kinds (propose_patch, generate_tests): ``patch_*`` static safety checks against the
   workspace (read-only).
6. when ``request.validation_profile`` is set: the profile must exist and the workspace must be
   trusted (otherwise a failing ``workspace_trusted`` check, not an exception); then the patch is
   applied to a temporary copy, the profile runs there, and the copy is removed.

``repairable`` is True only when every failing check is a *format* problem the model can fix in
one repair attempt (kind, emptiness, schema, citations, malformed diff). Unsafe paths, stale
bases, patches that do not apply and failing tests are never repairable: they escalate.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path

from multi_agent_delegate.contracts import (
    EXPECTED_OUTPUT_KIND,
    AppConfig,
    CancellationToken,
    ClassifyOutput,
    Clock,
    CodeOutput,
    ContextBundle,
    DelegateError,
    ExplanationOutput,
    ExtractOutput,
    LogAnalysisOutput,
    PatchOutput,
    ReviewOutput,
    SummaryOutput,
    TaskOutput,
    TaskRequest,
    TextOutput,
    ValidationCheck,
    ValidationReport,
)

from .evidence import check_evidence
from .json_schema import check_supported, validate_instance
from .patch import DEFAULT_COPY_EXCLUDES, DenyMatcher, PatchLimits, apply_to_copy, check_patch, remove_tree
from .runner import run_profile_detailed

__all__ = ["REPAIRABLE_CHECKS", "VALIDATOR_VERSION", "OutputValidator"]

VALIDATOR_VERSION = "w4-1"

#: Failing checks with these names are format problems a single repair prompt may fix.
REPAIRABLE_CHECKS: frozenset[str] = frozenset(
    {"output_kind", "non_empty", "output_schema", "evidence_present", "evidence_grounded", "patch_parse"}
)


def _blank(s: str | None) -> bool:
    return s is None or not s.strip()


def _non_empty_problems(out: TaskOutput) -> list[str]:
    if isinstance(out, SummaryOutput):
        return ["summary is empty"] if _blank(out.summary) else []
    if isinstance(out, ClassifyOutput):
        return ["label is empty"] if _blank(out.label) else []
    if isinstance(out, ExplanationOutput):
        return ["explanation is empty"] if _blank(out.explanation) else []
    if isinstance(out, ReviewOutput):
        problems = [f"findings[{i}] has an empty title" for i, f in enumerate(out.findings) if _blank(f.title)]
        if not out.findings and _blank(out.summary):
            problems.append("review has neither findings nor a summary")
        return problems
    if isinstance(out, LogAnalysisOutput):
        problems = [f"clusters[{i}] has an empty signature" for i, c in enumerate(out.clusters) if _blank(c.signature)]
        if not out.clusters and _blank(out.summary):
            problems.append("log analysis has neither clusters nor a summary")
        return problems
    if isinstance(out, PatchOutput):
        return ["diff is empty"] if _blank(out.diff) else []
    if isinstance(out, CodeOutput):
        return ["code is empty"] if _blank(out.code) else []
    if isinstance(out, TextOutput):
        return ["text is empty"] if _blank(out.text) else []
    return []  # ExtractOutput: emptiness is the schema's business


def _report(checks: Sequence[ValidationCheck]) -> ValidationReport:
    failing = [c for c in checks if not c.passed]
    return ValidationReport(
        passed=not failing,
        checks=tuple(checks),
        repairable=bool(failing) and all(c.name in REPAIRABLE_CHECKS for c in failing),
        validator_version=VALIDATOR_VERSION,
    )


def _fail(name: str, detail: str) -> ValidationCheck:
    return ValidationCheck(name=name, passed=False, detail=detail[:4000])


class OutputValidator:
    """Validates candidate outputs against the request, context and workspace.

    ``workspace_root`` maps a workspace id to its canonical root (normally the context layer's
    resolver); it may raise ``DelegateError``, which is reported as a failing check.
    """

    def __init__(
        self,
        config: AppConfig,
        workspace_root: Callable[[str], Path],
        *,
        patch_limits: PatchLimits | None = None,
        clock: Clock | None = None,
        copy_excludes: frozenset[str] = DEFAULT_COPY_EXCLUDES,
        temp_parent: Path | None = None,
    ) -> None:
        self._config = config
        self._workspace_root = workspace_root
        self._limits = patch_limits or PatchLimits()
        self._clock = clock
        self._excludes = copy_excludes
        self._temp_parent = temp_parent

    async def validate(
        self,
        request: TaskRequest,
        candidate: TaskOutput,
        context: ContextBundle,
        cancellation: CancellationToken,
    ) -> ValidationReport:
        cancellation.raise_if_cancelled()
        expected = EXPECTED_OUTPUT_KIND[request.task_type]
        if candidate.kind != expected:
            return _report([_fail("output_kind", f"expected kind {expected!r}, got {candidate.kind!r}")])
        checks = [ValidationCheck(name="output_kind", passed=True)]
        empty = _non_empty_problems(candidate)
        checks.append(ValidationCheck(name="non_empty", passed=not empty, detail="; ".join(empty)[:4000]))

        if isinstance(candidate, ExtractOutput):
            checks += self._schema_checks(request, candidate)
        checks += check_evidence(candidate, context)
        if isinstance(candidate, PatchOutput) and not empty:
            checks += await self._patch_checks(request, candidate, context, cancellation)
        cancellation.raise_if_cancelled()
        return _report(checks)

    # ------------------------------------------------------------ extract

    @staticmethod
    def _schema_checks(request: TaskRequest, out: ExtractOutput) -> list[ValidationCheck]:
        if request.output_schema is None:
            return []
        try:
            check_supported(request.output_schema)
        except DelegateError as e:
            return [_fail("output_schema_supported", e.safe_message)]
        errors = validate_instance(out.data, request.output_schema, check_schema=False)
        return [
            ValidationCheck(name="output_schema_supported", passed=True),
            ValidationCheck(name="output_schema", passed=not errors, detail="; ".join(errors)[:4000]),
        ]

    # ------------------------------------------------------------ patches

    async def _patch_checks(
        self,
        request: TaskRequest,
        patch: PatchOutput,
        context: ContextBundle,
        cancellation: CancellationToken,
    ) -> list[ValidationCheck]:
        ws = self._config.workspace(request.workspace_id)
        if ws is None:
            return [_fail("workspace", "workspace is not configured")]
        try:
            root = self._workspace_root(request.workspace_id)
        except DelegateError as e:
            return [_fail("workspace", e.safe_message)]

        result = await asyncio.to_thread(
            check_patch, patch, ws, root, base_hashes=context.file_hashes, limits=self._limits
        )
        checks = list(result.checks)
        if not result.passed or request.validation_profile is None:
            return checks
        cancellation.raise_if_cancelled()

        profile = self._config.profile(request.validation_profile)
        if profile is None:
            return [*checks, _fail("validation_profile", "validation profile is not configured")]
        if not ws.trusted:
            return [
                *checks,
                _fail(
                    "workspace_trusted",
                    "workspace not trusted: validation profiles execute repository code and only run "
                    "for workspaces configured trusted = true",
                ),
            ]
        assert result.parsed is not None
        try:
            copy_root = await asyncio.to_thread(
                apply_to_copy,
                root,
                result.parsed,
                excludes=self._excludes,
                temp_parent=self._temp_parent,
                deny=DenyMatcher.for_workspace(ws),
                limits=self._limits,
            )
        except DelegateError as e:
            return [*checks, _fail("patch_apply", e.safe_message)]
        checks.append(ValidationCheck(name="patch_apply", passed=True))
        try:
            run = await run_profile_detailed(profile, copy_root, cancellation, self._clock)
            redact = {str(copy_root): "<workspace-copy>", str(root): "<workspace>"}
            checks.append(run.to_check(redact))
        finally:
            with contextlib.suppress(OSError):
                await asyncio.to_thread(remove_tree, copy_root)
        return checks
