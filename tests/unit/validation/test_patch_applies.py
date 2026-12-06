"""P1-1 patch_applies: in-memory dry run of every hunk (read-only). Drafted by AGY, reviewed by Claude."""

from __future__ import annotations

from pathlib import Path

from multi_agent_delegate.contracts import PatchOutput, WorkspaceSpec
from multi_agent_delegate.validation.patch import (
    check_patch,
    dry_run_problems,
    parse_unified_diff,
    sha256_file,
)


def test_clean_modify(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"line1\nline2\n")
    diff = "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n line1\n-line2\n+line2_new\n"
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_context_mismatch(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"line1\nother\n")
    diff = "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n line1\n-line2\n+line2_new\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "hunk 1 of" in problems[0]


def test_missing_file(tmp_path: Path) -> None:
    diff = "--- a/missing.txt\n+++ b/missing.txt\n@@ -1,1 +1,1 @@\n-old\n+new\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "is missing" in problems[0]


def test_new_file_ok(tmp_path: Path) -> None:
    diff = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+hello\n+world\n"
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_new_file_already_exists(tmp_path: Path) -> None:
    (tmp_path / "new.txt").write_bytes(b"existing\n")
    diff = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,1 @@\n+hello\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "already exists" in problems[0]


def test_delete_ok(tmp_path: Path) -> None:
    (tmp_path / "gone.txt").write_bytes(b"bye\n")
    diff = "--- a/gone.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-bye\n"
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_delete_partial(tmp_path: Path) -> None:
    (tmp_path / "gone.txt").write_bytes(b"line1\nline2\n")
    diff = "--- a/gone.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-line1\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "is partial" in problems[0]


def test_rename_ok(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_bytes(b"hello\n")
    diff = (
        "diff --git a/old.txt b/new.txt\n"
        "rename from old.txt\n"
        "rename to new.txt\n"
        "--- a/old.txt\n"
        "+++ b/new.txt\n"
        "@@ -1,1 +1,1 @@\n"
        "-hello\n"
        "+world\n"
    )
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_rename_onto_existing(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_bytes(b"hello\n")
    (tmp_path / "new.txt").write_bytes(b"taken\n")
    diff = (
        "diff --git a/old.txt b/new.txt\n"
        "rename from old.txt\n"
        "rename to new.txt\n"
        "--- a/old.txt\n"
        "+++ b/new.txt\n"
        "@@ -1,1 +1,1 @@\n"
        "-hello\n"
        "+world\n"
    )
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "already exists" in problems[0]


def test_crlf_file_with_lf_diff(tmp_path: Path) -> None:
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nb\r\n")
    diff = "--- a/crlf.txt\n+++ b/crlf.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n"
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_non_utf8_file(tmp_path: Path) -> None:
    (tmp_path / "bin.txt").write_bytes(b"\xff\xfe\x00\x01")
    diff = "--- a/bin.txt\n+++ b/bin.txt\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "not UTF-8" in problems[0]


def test_create_then_modify_chaining(tmp_path: Path) -> None:
    diff = (
        "--- /dev/null\n"
        "+++ b/chained.txt\n"
        "@@ -0,0 +1,2 @@\n"
        "+one\n"
        "+two\n"
        "--- a/chained.txt\n"
        "+++ b/chained.txt\n"
        "@@ -1,2 +1,2 @@\n"
        " one\n"
        "-two\n"
        "+three\n"
    )
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []


def test_two_failing_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"x\n")
    diff = "--- a/a.txt\n+++ b/a.txt\n@@ -1,1 +1,1 @@\n-y\n+z\n--- a/b.txt\n+++ b/b.txt\n@@ -1,1 +1,1 @@\n-p\n+q\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 2
    assert "hunk 1 of" in problems[0]
    assert "is missing" in problems[1]


def test_check_patch_applies_and_read_only(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    original = b"line1\nline2\n"
    target.write_bytes(original)
    ws = WorkspaceSpec(id="w", root=str(tmp_path))
    hashes = {"a.txt": sha256_file(target)}

    clean_diff = "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n line1\n-line2\n+line2_new\n"
    clean_patch = PatchOutput(kind="patch", diff=clean_diff, expected_hashes=hashes, description="d")
    clean_res = check_patch(clean_patch, ws, tmp_path)
    assert [c.name for c in clean_res.checks][-1] == "patch_applies"
    assert clean_res.passed is True
    assert target.read_bytes() == original

    bad_diff = "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n line1\n-wrong\n+line2_new\n"
    bad_patch = PatchOutput(kind="patch", diff=bad_diff, expected_hashes=hashes, description="d")
    bad_res = check_patch(bad_patch, ws, tmp_path)
    assert [c.name for c in bad_res.checks][-1] == "patch_applies"
    assert bad_res.passed is False
    assert target.read_bytes() == original


def test_rename_then_modify_new_path_chains(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_bytes(b"hello\n")
    diff = (
        "diff --git a/old.txt b/new.txt\nsimilarity index 100%\nrename from old.txt\nrename to new.txt\n"
        "diff --git a/new.txt b/new.txt\n--- a/new.txt\n+++ b/new.txt\n@@ -1 +1 @@\n-hello\n+world\n"
    )
    assert dry_run_problems(parse_unified_diff(diff), tmp_path) == []
    assert (tmp_path / "old.txt").read_bytes() == b"hello\n"
    assert not (tmp_path / "new.txt").exists()


def test_modify_after_delete_in_same_diff_is_missing(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"x\n")
    diff = "--- a/a.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-x\n+y\n"
    problems = dry_run_problems(parse_unified_diff(diff), tmp_path)
    assert len(problems) == 1
    assert "is missing" in problems[0]
