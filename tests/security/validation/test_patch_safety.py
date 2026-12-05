"""T07: malicious, stale and overlapping patches are rejected; the original tree never changes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import DelegateError, PatchOutput, WorkspaceSpec
from multi_agent_delegate.validation.patch import (
    DenyMatcher,
    apply_to_copy,
    check_overlap,
    check_patch,
    parse_unified_diff,
    remove_tree,
    sha256_file,
)

from .conftest import FIXTURES, make_dir_link, tree_digest

SPEC = WorkspaceSpec(id="ws", root="/unused")
VALID_DIFF = (
    "--- a/src/app.py\n+++ b/src/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a + b\n+    return b + a\n"
)

#: fixture -> the check(s) that must fail
MALICIOUS: dict[str, set[str]] = {
    "traversal.patch": {"patch_paths"},
    "traversal_nested.patch": {"patch_paths"},
    "absolute_posix.patch": {"patch_paths"},
    "absolute_drive.patch": {"patch_paths"},
    "absolute_drive_relative.patch": {"patch_paths"},
    "unc.patch": {"patch_paths"},
    "device.patch": {"patch_paths"},
    "binary_git.patch": {"patch_binary"},
    "binary_files_differ.patch": {"patch_binary"},
    "env_file.patch": {"patch_forbidden"},
    "git_config.patch": {"patch_forbidden"},
    "git_hook.patch": {"patch_forbidden"},
    "rename_to_secret.patch": {"patch_forbidden"},
    "rename_from_secret.patch": {"patch_forbidden"},
    "symlink.patch": {"patch_paths"},
    "symlink_mode_change.patch": {"patch_paths"},
    "gitlink.patch": {"patch_paths"},
    "windows_trailing_dot.patch": {"patch_paths"},
    "windows_short_name.patch": {"patch_paths"},
    "windows_ads.patch": {"patch_paths"},
    "windows_device_name.patch": {"patch_paths"},
    "huge.patch": {"patch_limits"},
}


def test_every_fixture_is_covered() -> None:
    assert {p.name for p in FIXTURES.glob("*.patch")} == set(MALICIOUS)


@pytest.mark.parametrize("name", sorted(MALICIOUS))
def test_T07_malicious_fixture_rejected_and_tree_unchanged(name: str, workspace: Path, tmp_path: Path) -> None:
    diff = (FIXTURES / name).read_text(encoding="utf-8")
    hashes = {rel: sha256_file(workspace / rel) for rel in ("src/app.py", ".env", "id_rsa", ".git/config")}
    before_ws = tree_digest(workspace)
    before_parent = tree_digest(tmp_path)

    result = check_patch(PatchOutput(diff=diff, expected_hashes=hashes), SPEC, workspace)
    failing = {c.name for c in result.checks if not c.passed}
    assert not result.passed
    assert MALICIOUS[name] <= failing, (name, result.checks)

    # Defence in depth: applying directly is refused too (any DelegateError), never a write.
    with pytest.raises(DelegateError):
        apply_to_copy(workspace, diff, temp_parent=tmp_path, deny=DenyMatcher.for_workspace(SPEC))

    assert tree_digest(workspace) == before_ws
    assert tree_digest(tmp_path) == before_parent


def test_T07_stale_base_hash_rejected(workspace: Path) -> None:
    diff = VALID_DIFF
    base = sha256_file(workspace / "src/app.py")
    (workspace / "src/app.py").write_bytes(b"def add(a, b):\n    return a + b  # edited\n")
    before = tree_digest(workspace)
    result = check_patch(PatchOutput(diff=diff, expected_hashes={"src/app.py": base}), SPEC, workspace)
    failing = {c.name: c.detail for c in result.checks if not c.passed}
    assert set(failing) == {"patch_base_hashes"}
    assert "stale base" in failing["patch_base_hashes"]
    assert tree_digest(workspace) == before


def test_T07_new_file_must_not_exist(workspace: Path) -> None:
    diff = "--- /dev/null\n+++ b/README.md\n@@ -0,0 +1 @@\n+hijack\n"
    result = check_patch(PatchOutput(diff=diff), SPEC, workspace)
    assert any("already exists" in c.detail for c in result.checks if not c.passed)


def test_T07_rename_target_must_not_exist(workspace: Path) -> None:
    diff = "diff --git a/src/app.py b/README.md\nrename from src/app.py\nrename to README.md\n"
    h = sha256_file(workspace / "src/app.py")
    result = check_patch(PatchOutput(diff=diff, expected_hashes={"src/app.py": h}), SPEC, workspace)
    assert any("target already exists" in c.detail for c in result.checks if not c.passed)


def test_T07_modified_file_must_exist(workspace: Path) -> None:
    diff = "--- a/nope.py\n+++ b/nope.py\n@@ -1 +1 @@\n-a\n+b\n"
    result = check_patch(PatchOutput(diff=diff, expected_hashes={"nope.py": "0" * 64}), SPEC, workspace)
    assert any("does not exist" in c.detail for c in result.checks if not c.passed)


def test_T07_extra_deny_patterns(workspace: Path) -> None:
    spec = WorkspaceSpec(id="ws", root="/unused", extra_deny_patterns=("src/**",))
    diff = "--- /dev/null\n+++ b/src/new.py\n@@ -0,0 +1 @@\n+x\n"
    result = check_patch(PatchOutput(diff=diff), spec, workspace)
    assert {c.name for c in result.checks if not c.passed} == {"patch_forbidden"}


def test_T07_path_through_directory_link_rejected(workspace: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    if not make_dir_link(workspace / "linked", outside):
        pytest.skip("cannot create a symlink or junction on this host")
    diff = "--- /dev/null\n+++ b/linked/pwned.txt\n@@ -0,0 +1 @@\n+x\n"
    result = check_patch(PatchOutput(diff=diff), SPEC, workspace)
    failing = {c.name: c.detail for c in result.checks if not c.passed}
    assert "patch_containment" in failing
    # the copy never contains the link, so applying cannot write through it either
    copy = apply_to_copy(workspace, diff, temp_parent=tmp_path)
    try:
        assert not (copy / "linked").is_symlink()
        assert (copy / "linked" / "pwned.txt").exists()
    finally:
        remove_tree(copy)
    assert list(outside.iterdir()) == []


def test_T07_valid_patch_applies_only_to_copy(workspace: Path, tmp_path: Path) -> None:
    diff = VALID_DIFF
    h = sha256_file(workspace / "src/app.py")
    before = tree_digest(workspace)
    result = check_patch(PatchOutput(diff=diff, expected_hashes={"src/app.py": h}), SPEC, workspace)
    assert result.passed, result.checks
    copy = apply_to_copy(workspace, diff, temp_parent=tmp_path)
    try:
        assert hashlib.sha256((copy / "src/app.py").read_bytes()).hexdigest() != h
        assert not (copy / ".git").exists()
    finally:
        remove_tree(copy)
    assert tree_digest(workspace) == before
    assert not copy.exists()


class TestOverlap:
    def test_T07_overlap_rejected(self) -> None:
        a = PatchOutput(diff="--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b\n")
        b = PatchOutput(diff="--- a/SRC\\App.py\n+++ b/SRC\\App.py\n@@ -5 +5 @@\n-c\n+d\n")
        check = check_overlap([a, b])
        assert not check.passed
        assert "patch 0 and patch 1" in check.detail

    def test_T07_rename_target_overlap(self) -> None:
        a = parse_unified_diff("diff --git a/x.py b/y.py\nrename from x.py\nrename to y.py\n")
        b = parse_unified_diff("--- /dev/null\n+++ b/y.py\n@@ -0,0 +1 @@\n+x\n")
        assert not check_overlap([a, b]).passed

    def test_T07_disjoint_patches_pass(self) -> None:
        a = parse_unified_diff("--- /dev/null\n+++ b/tests/test_a.py\n@@ -0,0 +1 @@\n+x\n")
        b = parse_unified_diff("--- /dev/null\n+++ b/tests/test_b.py\n@@ -0,0 +1 @@\n+x\n")
        assert check_overlap([a, b]).passed
