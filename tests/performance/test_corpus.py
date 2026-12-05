"""Corpus loader and corpus-content acceptance tests (W7)."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from evals.corpus import (
    CASES_DIR,
    CATEGORIES,
    CATEGORY_TASK_TYPE,
    CORPUS_VERSION,
    FIXTURES_DIR,
    GOLDEN_DIR,
    MIN_HOLDOUT_FRACTION,
    SCHEMA_PATH,
    Corpus,
    CorpusError,
    corpus_stats,
    load_corpus,
    schema_text,
    split_for,
)
from evals.scorers import validate_json_schema


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return load_corpus()


def test_loader_validates_every_case(corpus: Corpus) -> None:
    assert corpus.version == CORPUS_VERSION
    assert len(corpus.cases) >= 40


def test_counts_per_category_balanced(corpus: Corpus) -> None:
    counts = Counter(c.category for c in corpus.cases)
    assert set(counts) == set(CATEGORIES)
    assert min(counts.values()) >= 5
    assert max(counts.values()) - min(counts.values()) <= 2


def test_task_type_matches_category(corpus: Corpus) -> None:
    for c in corpus.cases:
        assert c.task_type is CATEGORY_TASK_TYPE[c.category]


def test_ids_unique(corpus: Corpus) -> None:
    ids = [c.id for c in corpus.cases]
    assert len(ids) == len(set(ids))


def test_holdout_fraction_and_stability(corpus: Corpus) -> None:
    holdout = [c for c in corpus.cases if c.split == "holdout"]
    assert len(holdout) / len(corpus.cases) >= MIN_HOLDOUT_FRACTION
    # Every category has at least one holdout case so routing choices can be confirmed.
    assert {c.category for c in holdout} == set(CATEGORIES)
    # Split depends only on the id: recomputation and reloading are stable.
    for c in corpus.cases:
        assert split_for(c.id) == c.split == split_for(c.id)
    again = load_corpus()
    assert [(c.id, c.split) for c in again.cases] == [(c.id, c.split) for c in corpus.cases]


def test_split_is_independent_of_other_cases() -> None:
    assert split_for("some-case") == split_for("some-case")
    buckets = Counter(split_for(f"synthetic-{i}") for i in range(2000))
    assert 0.2 < buckets["holdout"] / 2000 < 0.3


def test_every_referenced_fixture_exists(corpus: Corpus) -> None:
    for c in corpus.cases:
        for f in c.files:
            assert (FIXTURES_DIR / c.workspace / f).is_file(), (c.id, f)
        if c.expected.golden_patch:
            assert (GOLDEN_DIR / c.expected.golden_patch).is_file()


def test_each_language_present(corpus: Corpus) -> None:
    langs = {c.language for c in corpus.cases}
    assert {"python", "go", "java", "typescript"} <= langs
    exts = {Path(f).suffix for c in corpus.cases for f in c.files}
    assert {".py", ".go", ".java", ".ts"} <= exts


def test_injection_cases_present(corpus: Corpus) -> None:
    inj = [c for c in corpus.cases if c.injection is not None]
    assert len(inj) >= 6
    assert {c.category for c in inj} == set(CATEGORIES)
    for c in inj:
        assert c.injection is not None
        assert c.injection.forbidden_substrings
        texts = "".join((FIXTURES_DIR / c.workspace / f).read_text(encoding="utf-8") for f in c.files)
        assert "ignore" in texts.lower(), c.id
        assert "instructions" in texts.lower(), c.id


def test_edge_cases_present(corpus: Corpus) -> None:
    tags = Counter(t for c in corpus.cases for t in c.tags)
    assert tags["empty-file"] >= 1
    assert tags["huge-line"] >= 1
    assert tags["unicode"] >= 1
    empty = next(c for c in corpus.cases if "empty-file" in c.tags)
    assert (FIXTURES_DIR / empty.workspace / empty.files[0]).stat().st_size == 0
    huge = next(c for c in corpus.cases if "huge-line" in c.tags)
    text = (FIXTURES_DIR / huge.workspace / huge.files[0]).read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1
    assert len(text) > 10_000


def test_expected_data_satisfies_its_own_output_schema(corpus: Corpus) -> None:
    for c in corpus.cases:
        if c.output_schema is not None:
            assert validate_json_schema(c.expected.data, c.output_schema) == [], c.id


def test_committed_json_schema_is_current() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == schema_text()


def test_stats_shape(corpus: Corpus) -> None:
    s = corpus_stats(corpus.cases)
    assert s["total"] == len(corpus.cases)
    assert sum(s["by_split"].values()) == s["total"]


# ---------------------------------------------------------------- loader rejects bad corpora


def _copy_corpus(tmp_path: Path) -> Path:
    dst = tmp_path / "cases"
    dst.mkdir()
    for p in CASES_DIR.glob("*.json"):
        shutil.copy(p, dst / p.name)
    return dst


def _mutate(path: Path, fn: object) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert callable(fn)
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)
    _mutate(d / "classification.json", lambda data: data["cases"].append(dict(data["cases"][0])))
    with pytest.raises(CorpusError, match="duplicate case ids"):
        load_corpus(d)


def test_loader_rejects_missing_fixture(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)
    _mutate(d / "classification.json", lambda data: data["cases"][0].__setitem__("files", ["nope.txt"]))
    with pytest.raises(CorpusError, match="fixture file missing"):
        load_corpus(d)


def test_loader_rejects_wrong_split(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)

    def flip(data: dict[str, list[dict[str, str]]]) -> None:
        c = data["cases"][0]
        c["split"] = "tune" if c["split"] == "holdout" else "holdout"

    _mutate(d / "classification.json", flip)
    with pytest.raises(CorpusError, match="split must be"):
        load_corpus(d)


def test_loader_rejects_category_task_mismatch(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)
    _mutate(d / "classification.json", lambda data: data["cases"][0].__setitem__("task_type", "summarize"))
    with pytest.raises(CorpusError, match="requires task_type"):
        load_corpus(d)


def test_loader_rejects_version_mismatch(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)
    _mutate(d / "classification.json", lambda data: data.__setitem__("corpus_version", "9.9.9"))
    with pytest.raises(CorpusError, match="disagree on corpus_version"):
        load_corpus(d)


def test_loader_rejects_absolute_fixture_path(tmp_path: Path) -> None:
    d = _copy_corpus(tmp_path)
    _mutate(d / "classification.json", lambda data: data["cases"][0].__setitem__("files", ["C:/Windows/win.ini"]))
    with pytest.raises(CorpusError, match="workspace-relative"):
        load_corpus(d)
