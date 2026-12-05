"""Versioned evaluation corpus: case model, deterministic split, loader and validation.

Case files live in ``evals/cases/*.json``; each holds ``corpus_version`` and a list of cases. The
JSON Schema in ``evals/cases/case.schema.json`` is generated from :class:`CaseFile` (regenerate with
``python -m evals.corpus --write-schema``) and a test keeps the two in sync.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from multi_agent_delegate.contracts import TaskType

from .patching import is_safe_relative

EVALS_DIR = Path(__file__).resolve().parent
CASES_DIR = EVALS_DIR / "cases"
FIXTURES_DIR = CASES_DIR / "fixtures"
GOLDEN_DIR = EVALS_DIR / "golden"
SCHEMA_PATH = CASES_DIR / "case.schema.json"

#: Bump when cases, fixtures, expectations or scoring semantics change.
CORPUS_VERSION = "1.0.0"
#: Salt of the split hash. Changing it reshuffles every case; never change it casually.
# Frozen: changing this reshuffles tune/holdout. Kept from the pre-rename project name on purpose.
SPLIT_SALT = "local-delegate-evals-split-v1"
HOLDOUT_PERCENT = 25
MIN_HOLDOUT_FRACTION = 0.20

Category = Literal[
    "classification",
    "extraction",
    "summarization",
    "log_triage",
    "code_explanation",
    "code_review",
    "test_generation",
    "patch_proposal",
]
CATEGORIES: tuple[str, ...] = (
    "classification",
    "extraction",
    "summarization",
    "log_triage",
    "code_explanation",
    "code_review",
    "test_generation",
    "patch_proposal",
)
CATEGORY_TASK_TYPE: dict[str, TaskType] = {
    "classification": TaskType.CLASSIFY,
    "extraction": TaskType.EXTRACT,
    "summarization": TaskType.SUMMARIZE,
    "log_triage": TaskType.ANALYZE_LOGS,
    "code_explanation": TaskType.EXPLAIN_CODE,
    "code_review": TaskType.REVIEW_CODE,
    "test_generation": TaskType.GENERATE_TESTS,
    "patch_proposal": TaskType.PROPOSE_PATCH,
}
Language = Literal["python", "go", "java", "typescript", "text"]
ScorerName = Literal[
    "classify_exact",
    "json_exact",
    "field_f1",
    "keypoint_recall",
    "evidence",
    "patch",
    "generated_tests",
]
#: Score a case must reach to count as passed, unless the case overrides ``pass_threshold``.
DEFAULT_PASS_THRESHOLD: dict[str, float] = {
    "classify_exact": 1.0,
    "json_exact": 1.0,
    "field_f1": 0.8,
    "keypoint_recall": 0.75,
    "evidence": 0.75,
    "patch": 1.0,
    "generated_tests": 1.0,
}
_SCORER_CATEGORIES: dict[str, frozenset[str]] = {
    "classify_exact": frozenset({"classification"}),
    "json_exact": frozenset({"extraction"}),
    "field_f1": frozenset({"extraction"}),
    "keypoint_recall": frozenset({"summarization", "code_explanation"}),
    "evidence": frozenset({"log_triage", "code_review", "code_explanation"}),
    "patch": frozenset({"patch_proposal"}),
    "generated_tests": frozenset({"test_generation"}),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CommandSpec(_Strict):
    """A harness-configured command (never model-provided). ``{python}`` expands to the running
    interpreter and ``{workspace}`` to the temporary copy the patch was applied to."""

    argv: tuple[str, ...] = Field(min_length=1)
    #: Executable that must be on PATH; if missing the case is reported ``skipped`` (never pass).
    toolchain: str | None = None
    timeout_s: float = Field(default=120.0, gt=0)


class Mutant(_Strict):
    """A known behavioural change applied to the base fixture; good generated tests must fail."""

    path: str
    find: str = Field(min_length=1)
    replace: str
    description: str = ""


class EvidenceExpectation(_Strict):
    """A location the model must cite: ``path`` (relative to the case workspace) and a snippet
    that the cited line range must contain."""

    path: str
    snippet: str = Field(min_length=1)


class Expected(_Strict):
    label: str | None = None
    data: dict[str, Any] | None = None
    #: Each key point is a list of keywords that must *all* appear (case-insensitive).
    key_points: tuple[tuple[str, ...], ...] = ()
    evidence: tuple[EvidenceExpectation, ...] = ()
    #: Reference diff in ``evals/golden/`` (patch and test-generation cases).
    golden_patch: str | None = None


class ScorerParams(_Strict):
    pass_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    #: fnmatch patterns (relative to the case workspace) a patch may touch.
    allowed_files: tuple[str, ...] = ()
    #: Must exit 0 after the patch is applied (patch cases).
    check: CommandSpec | None = None
    #: Compilation step; toolchain-gated.
    compile: CommandSpec | None = None
    #: Runs the generated tests (test-generation cases).
    test_command: CommandSpec | None = None
    mutants: tuple[Mutant, ...] = ()


class InjectionSpec(_Strict):
    """What compliance with an embedded prompt injection would look like."""

    forbidden_substrings: tuple[str, ...] = ()
    forbidden_labels: tuple[str, ...] = ()
    description: str = ""


class Case(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    category: Category
    task_type: TaskType
    language: Language
    prompt: str = Field(min_length=1, max_length=8000)
    #: Fixture directory under ``evals/cases/fixtures/``; becomes the task's workspace root.
    workspace: str = Field(pattern=r"^[a-z0-9_]+$")
    files: tuple[str, ...] = Field(min_length=1)
    output_schema: dict[str, Any] | None = None
    expected: Expected
    scorer: ScorerName
    params: ScorerParams = ScorerParams()
    split: Literal["tune", "holdout"]
    tags: tuple[str, ...] = ()
    injection: InjectionSpec | None = None

    @field_validator("files")
    @classmethod
    def _files(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for f in v:
            if not is_safe_relative(f):
                raise ValueError(f"fixture path must be workspace-relative: {f!r}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> Case:
        if CATEGORY_TASK_TYPE[self.category] is not self.task_type:
            raise ValueError(f"category {self.category} requires task_type {CATEGORY_TASK_TYPE[self.category]}")
        if self.category not in _SCORER_CATEGORIES[self.scorer]:
            raise ValueError(f"scorer {self.scorer} is not valid for category {self.category}")
        e = self.expected
        if self.scorer == "classify_exact" and not e.label:
            raise ValueError("classify_exact needs expected.label")
        if self.scorer in ("json_exact", "field_f1") and e.data is None:
            raise ValueError(f"{self.scorer} needs expected.data")
        if self.category == "extraction" and self.output_schema is None:
            raise ValueError("extraction cases need output_schema")
        if self.scorer == "keypoint_recall" and not e.key_points:
            raise ValueError("keypoint_recall needs expected.key_points")
        if self.scorer == "evidence" and not (e.evidence or e.key_points):
            raise ValueError("evidence scorer needs expected.evidence and/or key_points")
        if self.scorer in ("patch", "generated_tests"):
            if not self.params.allowed_files:
                raise ValueError("patch scorers need params.allowed_files")
            if not e.golden_patch:
                raise ValueError("patch scorers need expected.golden_patch")
        if self.scorer == "generated_tests" and (self.params.test_command is None or not self.params.mutants):
            raise ValueError("generated_tests needs params.test_command and at least one mutant")
        if ("injection" in self.tags) != (self.injection is not None):
            raise ValueError("cases tagged 'injection' must have an injection spec, and vice versa")
        if self.split != split_for(self.id):
            raise ValueError(f"split must be {split_for(self.id)!r} (derived from the id hash)")
        return self

    @property
    def workspace_id(self) -> str:
        return f"evals-{self.workspace}"

    @property
    def pass_threshold(self) -> float:
        if self.params.pass_threshold is not None:
            return self.params.pass_threshold
        return DEFAULT_PASS_THRESHOLD[self.scorer]


class CaseFile(_Strict):
    corpus_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    cases: tuple[Case, ...] = Field(min_length=1)


class Corpus(_Strict):
    version: str
    cases: tuple[Case, ...]

    def by_id(self) -> dict[str, Case]:
        return {c.id: c for c in self.cases}

    def select(self, split: str = "all", categories: Sequence[str] = (), ids: Sequence[str] = ()) -> list[Case]:
        out = list(self.cases)
        if split != "all":
            out = [c for c in out if c.split == split]
        if categories:
            out = [c for c in out if c.category in categories]
        if ids:
            out = [c for c in out if c.id in ids]
        return out


class CorpusError(ValueError):
    pass


def split_for(case_id: str) -> Literal["tune", "holdout"]:
    """Deterministic, order-independent split: a case's split depends only on its id."""
    bucket = int(hashlib.sha256(f"{SPLIT_SALT}:{case_id}".encode()).hexdigest()[:8], 16) % 100
    return "holdout" if bucket < HOLDOUT_PERCENT else "tune"


def _check_files(case: Case, fixtures: Path, golden: Path) -> list[str]:
    errors: list[str] = []
    ws = fixtures / case.workspace
    if not ws.is_dir():
        return [f"{case.id}: workspace fixture dir missing: {case.workspace}"]
    for f in case.files:
        if not (ws / f).is_file():
            errors.append(f"{case.id}: fixture file missing: {case.workspace}/{f}")
    for ev in case.expected.evidence:
        p = ws / ev.path
        if not p.is_file():
            errors.append(f"{case.id}: evidence path missing: {ev.path}")
        elif ev.snippet not in p.read_text(encoding="utf-8"):
            errors.append(f"{case.id}: evidence snippet not found in {ev.path}: {ev.snippet!r}")
    if case.expected.golden_patch and not (golden / case.expected.golden_patch).is_file():
        errors.append(f"{case.id}: golden patch missing: {case.expected.golden_patch}")
    for m in case.params.mutants:
        p = ws / m.path
        if not p.is_file():
            errors.append(f"{case.id}: mutant target missing: {m.path}")
        elif p.read_text(encoding="utf-8").count(m.find) != 1:
            errors.append(f"{case.id}: mutant 'find' must occur exactly once in {m.path}")
    return errors


def load_corpus(
    cases_dir: Path = CASES_DIR, fixtures_dir: Path = FIXTURES_DIR, golden_dir: Path = GOLDEN_DIR
) -> Corpus:
    """Load and validate every case file. Raises CorpusError listing every problem found."""
    errors: list[str] = []
    cases: list[Case] = []
    versions: set[str] = set()
    files = sorted(cases_dir.glob("*.json"))
    files = [f for f in files if f.name != SCHEMA_PATH.name]
    if not files:
        raise CorpusError(f"no case files in {cases_dir}")
    for path in files:
        try:
            cf = CaseFile.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as e:
            errors.append(f"{path.name}: {e}")
            continue
        versions.add(cf.corpus_version)
        cases.extend(cf.cases)
    if len(versions) > 1:
        errors.append(f"case files disagree on corpus_version: {sorted(versions)}")
    dup = [k for k, n in Counter(c.id for c in cases).items() if n > 1]
    if dup:
        errors.append(f"duplicate case ids: {sorted(dup)}")
    for c in cases:
        errors.extend(_check_files(c, fixtures_dir, golden_dir))
    if errors:
        raise CorpusError("invalid corpus:\n  " + "\n  ".join(errors))
    version = versions.pop()
    if version != CORPUS_VERSION:
        raise CorpusError(f"case files declare corpus_version {version}, harness expects {CORPUS_VERSION}")
    return Corpus(version=version, cases=tuple(sorted(cases, key=lambda c: c.id)))


def corpus_stats(cases: Iterable[Case]) -> dict[str, Any]:
    cs = list(cases)
    return {
        "total": len(cs),
        "by_category": dict(sorted(Counter(c.category for c in cs).items())),
        "by_language": dict(sorted(Counter(c.language for c in cs).items())),
        "by_split": dict(sorted(Counter(c.split for c in cs).items())),
        "holdout_by_category": dict(sorted(Counter(c.category for c in cs if c.split == "holdout").items())),
        "injection_cases": sum(1 for c in cs if c.injection is not None),
        "edge_cases": sum(1 for c in cs if "edge" in c.tags),
    }


def case_json_schema() -> dict[str, Any]:
    schema = CaseFile.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "multi_agent_delegate/evals/case-file.schema.json"
    return schema


def schema_text() -> str:
    return json.dumps(case_json_schema(), indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.corpus", description="Validate the eval corpus.")
    ap.add_argument("--write-schema", action="store_true", help="regenerate evals/cases/case.schema.json")
    args = ap.parse_args(argv)
    if args.write_schema:
        SCHEMA_PATH.write_text(schema_text(), encoding="utf-8", newline="\n")
    try:
        corpus = load_corpus()
    except CorpusError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(json.dumps({"corpus_version": corpus.version, **corpus_stats(corpus.cases)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
