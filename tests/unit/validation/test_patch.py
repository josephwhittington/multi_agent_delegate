"""Unified diff parsing, rendering, path policy and application to a temp copy."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.contracts import DelegateError, ErrorCode, PatchOutput, WorkspaceSpec
from multi_agent_delegate.validation.patch import (
    DenyMatcher,
    FilePatch,
    Hunk,
    HunkLine,
    ParsedPatch,
    PatchLimits,
    apply_to_copy,
    check_overlap,
    check_patch,
    limit_problems,
    parse_unified_diff,
    patched_copy,
    path_problem,
    remove_tree,
    render_patch,
    sha256_file,
)

SIMPLE = """diff --git a/src/app.py b/src/app.py
index 111..222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,3 @@ def add
 def add(a, b):
-    return a + b
+    # sum
+    return b + a
"""


def bad_diff(text: str) -> DelegateError:
    with pytest.raises(DelegateError) as ei:
        parse_unified_diff(text)
    assert ei.value.code is ErrorCode.BAD_OUTPUT
    assert ei.value.retryable
    return ei.value


class TestParse:
    def test_simple(self) -> None:
        p = parse_unified_diff(SIMPLE)
        assert len(p.files) == 1
        f = p.files[0]
        assert (f.old_path, f.new_path) == ("src/app.py", "src/app.py")
        assert f.hunks[0].section == " def add"
        assert [ln.op for ln in f.hunks[0].lines] == [" ", "-", "+", "+"]
        assert p.changed_lines == 3
        assert p.hunk_count == 1
        assert p.touched_paths == ("src/app.py",)

    def test_plain_diff_with_prose_and_timestamps_and_crlf(self) -> None:
        text = (
            "Here is the patch:\r\n--- src/x.py\t2024-01-01\r\n+++ src/x.py\t2024-01-02\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
        )
        f = parse_unified_diff(text).files[0]
        assert f.old_path == "src/x.py"
        assert f.hunks[0].lines == (HunkLine("-", "a"), HunkLine("+", "b"))

    def test_new_and_deleted_files(self) -> None:
        text = (
            "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+x\n+y\n"
            "--- a/old.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone\n"
        )
        p = parse_unified_diff(text)
        assert p.files[0].is_new
        assert not p.files[0].is_delete
        assert p.files[1].is_delete
        assert p.touched_paths == ("new.txt", "old.txt")

    def test_git_new_empty_file_and_mode_change_and_delete_header(self) -> None:
        text = (
            "diff --git a/empty.txt b/empty.txt\nnew file mode 100644\nindex 0000000..e69de29\n"
            "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
            "diff --git a/gone.txt b/gone.txt\ndeleted file mode 100644\n"
        )
        p = parse_unified_diff(text)
        assert p.files[0].is_new
        assert p.files[0].new_mode == "100644"
        assert (p.files[1].old_mode, p.files[1].new_mode) == ("100644", "100755")
        assert p.files[2].is_delete

    def test_rename_and_copy(self) -> None:
        text = (
            "diff --git a/a.py b/b.py\nsimilarity index 90%\nrename from a.py\nrename to b.py\n"
            "--- a/a.py\n+++ b/b.py\n@@ -1 +1 @@\n-x\n+y\n"
            "diff --git a/c.py b/d.py\ncopy from c.py\ncopy to d.py\n"
        )
        p = parse_unified_diff(text)
        assert p.files[0].rename
        assert p.files[0].paths == ("a.py", "b.py")
        assert p.files[1].copy
        assert p.files[1].paths == ("c.py", "d.py")

    def test_git_header_with_spaces(self) -> None:
        p = parse_unified_diff("diff --git a/x b/y b/x b/y\nold mode 100644\nnew mode 100755\n")
        assert p.files[0].paths == ("x b/y",)
        q = parse_unified_diff("diff --git a/one b/two\nold mode 100644\nnew mode 100755\n")
        assert q.files[0].paths == ("one", "two")

    def test_no_newline_markers(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        lines = parse_unified_diff(text).files[0].hunks[0].lines
        assert lines == (HunkLine("-", "a", True), HunkLine("+", "b", True))

    def test_empty_context_line_tolerated(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n"
        lines = parse_unified_diff(text).files[0].hunks[0].lines
        assert lines[1] == HunkLine(" ", "")

    def test_binary_marker_sets_flag(self) -> None:
        p = parse_unified_diff("Binary files a/x.png and b/x.png differ\n")
        assert p.files[0].binary

    @pytest.mark.parametrize(
        ("text", "fragment"),
        [
            ("", "no file sections"),
            ("just prose\n", "no file sections"),
            ("@@ -1 +1 @@\n-a\n+b\n", "without ---/+++"),
            ("--- a/f\n+++ b/f\n@@ -1 +1 @\n-a\n", "invalid hunk header"),
            ("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n+b\n", "shorter"),
            ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n+c\n", "longer"),
            ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n*a\n", "unexpected line"),
            ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n\\ No newline\n", "marker before"),
            ("--- a/f\n+++ b/f\n@@ -0,1 +1 @@\n-a\n+b\n", "line 0"),
            ('--- "a/f"\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n', "quoted"),
            ("--- \n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n", "empty path"),
            ("--- /dev/null\n+++ /dev/null\n", "no usable path"),
            ('diff --git "a/x" "b/x"\n', "quoted"),
            ('diff --git a/x b/y\nrename from "x"\n', "quoted"),
            ("diff --git a/x b/y\nrename to \n", "empty value"),
            ("diff --git a/x b/x\nold mode 12\n", "invalid file mode"),
            ("diff --git x y\nold mode 100644\n", "no usable path"),
            ("x" * (8 * 1024 * 1024 + 1), "too large"),
        ],
    )
    def test_malformed(self, text: str, fragment: str) -> None:
        assert fragment in bad_diff(text).safe_message

    @settings(max_examples=300, deadline=None)
    @given(st.text(alphabet=st.sampled_from(list("-+ @,0123456789abd/\\\n\tgit:")), max_size=300))
    def test_random_diffish_text_never_crashes(self, text: str) -> None:
        code = None
        try:
            parse_unified_diff(text)
        except DelegateError as e:
            code = e.code
        assert code in (None, ErrorCode.BAD_OUTPUT)

    @settings(max_examples=100, deadline=None)
    @given(st.text(max_size=300))
    def test_random_text_never_crashes(self, text: str) -> None:
        code = None
        try:
            parse_unified_diff(text)
        except DelegateError as e:
            code = e.code
        assert code in (None, ErrorCode.BAD_OUTPUT)


_SEG = st.text(alphabet="abcdefghij_", min_size=1, max_size=6)
_LINE = st.text(alphabet="abc xyz()=+-#", max_size=12)


@st.composite
def simple_patches(draw: st.DrawFn) -> ParsedPatch:
    files = []
    names = draw(st.lists(st.lists(_SEG, min_size=1, max_size=3).map("/".join), min_size=1, max_size=3, unique=True))
    for name in names:
        hunks = []
        start = 1
        for _ in range(draw(st.integers(1, 3))):
            ctx = draw(st.lists(_LINE, max_size=2))
            removed = draw(st.lists(_LINE, max_size=3))
            added = draw(st.lists(_LINE, max_size=3))
            if not (ctx or removed or added):
                added = ["x"]
            lines = (
                tuple(HunkLine(" ", c) for c in ctx)
                + tuple(HunkLine("-", r) for r in removed)
                + tuple(HunkLine("+", a) for a in added)
            )
            old_len = len(ctx) + len(removed)
            new_len = len(ctx) + len(added)
            hunks.append(Hunk(start if old_len else 0, old_len, start if new_len else 0, new_len, lines))
            start += old_len + 5
        files.append(FilePatch(old_path=name, new_path=name, hunks=tuple(hunks)))
    return ParsedPatch(files=tuple(files))


class TestRender:
    @settings(max_examples=150, deadline=None)
    @given(simple_patches())
    def test_round_trip(self, patch: ParsedPatch) -> None:
        assert parse_unified_diff(render_patch(patch)) == patch

    def test_round_trip_headers(self) -> None:
        text = (
            "diff --git a/a.py b/b.py\nrename from a.py\nrename to b.py\n"
            "diff --git a/c b/d\ncopy from c\ncopy to d\n"
            "diff --git a/n b/n\nnew file mode 100755\n--- /dev/null\n+++ b/n\n@@ -0,0 +1 @@\n+x\n"
            "\\ No newline at end of file\n"
            "diff --git a/g b/g\ndeleted file mode 100644\n--- a/g\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
            "diff --git a/m b/m\nold mode 100644\nnew mode 100755\n"
        )
        p = parse_unified_diff(text)
        assert parse_unified_diff(render_patch(p)) == p

    def test_binary_renders_marker(self) -> None:
        p = ParsedPatch((FilePatch("x.png", "x.png", binary=True),))
        assert "Binary files a/x.png and b/x.png differ" in render_patch(p)


class TestPathPolicy:
    @pytest.mark.parametrize(
        "path",
        [
            "",
            "a\x00b",
            "a\nb",
            "/etc/passwd",
            "\\\\server\\share\\x",
            "//server/share/x",
            "\\\\?\\C:\\x",
            "C:/x",
            "C:x",
            "c:\\x",
            "../x",
            "a/../../x",
            "a\\..\\x",
            ".",
            "a/b:stream",
            "a/b?",
            "a/b*",
            ".env.",
            "dir /x",
            " x",
            "CON",
            "src/nul.txt",
            "com1.log",
            "LPT9",
            "GIT~1/config",
            "x" * 1025,
        ],
    )
    def test_rejected(self, path: str) -> None:
        assert path_problem(path) is not None

    @pytest.mark.parametrize("path", ["src/app.py", "./src/app.py", "a//b", "tests\\test_x.py", "console.py", "a.b.c"])
    def test_accepted(self, path: str) -> None:
        assert path_problem(path) is None

    @pytest.mark.parametrize(
        ("path", "denied"),
        [
            (".env", True),
            (".ENV", True),
            ("config/.env.local", True),
            ("keys/server.pem", True),
            ("deploy/id_rsa.pub", True),
            ("src/my_secret_store.py", True),
            ("aws_credentials/x.txt", True),
            (".git/config", True),
            ("sub/.GIT/hooks/pre-commit", True),
            (".git", True),
            ("src/app.py", False),
            ("src/environment.py", False),
            (".github/workflows/ci.yml", False),
            (".gitignore", False),
        ],
    )
    def test_default_deny_list(self, path: str, denied: bool) -> None:
        matcher = DenyMatcher.for_workspace(WorkspaceSpec(id="ws", root="/x"))
        assert (matcher.match(path) is not None) is denied

    def test_custom_patterns(self) -> None:
        m = DenyMatcher(("build/**", "docs/*.md", "data[0-9].csv", "[!a]x.txt", "**/gen/*.py"))
        assert m.match("build/a/b.c")
        assert m.match("pkg/build/x")
        assert m.match("docs/a.md")
        assert not m.match("docs/a/b.md")
        assert m.match("data7.csv")
        assert not m.match("dataX.csv")
        assert m.match("bx.txt")
        assert not m.match("ax.txt")
        assert m.match("a/b/gen/x.py")
        assert m.match("[unclosed") is None
        assert DenyMatcher(("[unclosed",)).match("[unclosed")


class TestLimits:
    def test_limits(self) -> None:
        p = parse_unified_diff(SIMPLE)
        assert limit_problems(p, PatchLimits()) == []
        problems = limit_problems(p, PatchLimits(max_files=0, max_hunks=0, max_changed_lines=2))
        assert len(problems) == 3


def write(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    write(
        root,
        {
            "src/app.py": b"def add(a, b):\n    return a + b\n",
            "crlf.txt": b"one\r\ntwo\r\nthree\r\n",
            "noeol.txt": b"alpha\nbeta",
            "many.txt": b"".join(f"l{i}\n".encode() for i in range(1, 21)),
            "latin1.txt": "caf\xe9\n".encode("latin-1"),
            ".git/config": b"[core]\n",
            "node_modules/x/index.js": b"x\n",
        },
    )
    return root


def apply(ws: Path, diff: str) -> Path:
    return apply_to_copy(ws, diff, temp_parent=ws.parent)


class TestApply:
    def test_modify_and_exclusions(self, ws: Path) -> None:
        copy = apply(ws, SIMPLE)
        try:
            assert (copy / "src/app.py").read_bytes() == b"def add(a, b):\n    # sum\n    return b + a\n"
            assert not (copy / ".git").exists()
            assert not (copy / "node_modules").exists()
            assert (ws / "src/app.py").read_bytes() == b"def add(a, b):\n    return a + b\n"
        finally:
            remove_tree(copy)
        assert not copy.exists()

    def test_crlf_preserved(self, ws: Path) -> None:
        copy = apply(ws, "--- a/crlf.txt\n+++ b/crlf.txt\n@@ -2 +2,2 @@\n-two\n+TWO\n+2b\n")
        try:
            assert (copy / "crlf.txt").read_bytes() == b"one\r\nTWO\r\n2b\r\nthree\r\n"
        finally:
            remove_tree(copy)

    def test_no_eol_handling(self, ws: Path) -> None:
        diff = (
            "--- a/noeol.txt\n+++ b/noeol.txt\n@@ -1,2 +1,3 @@\n alpha\n-beta\n\\ No newline at end of file\n"
            "+beta\n+gamma\n\\ No newline at end of file\n"
        )
        with patched_copy(ws, diff, temp_parent=ws.parent) as copy:
            assert (copy / "noeol.txt").read_bytes() == b"alpha\nbeta\ngamma"

    def test_append_after_missing_eol_gets_newline(self, ws: Path) -> None:
        diff = "--- a/noeol.txt\n+++ b/noeol.txt\n@@ -2 +2,2 @@\n beta\n+gamma\n"
        with patched_copy(ws, diff, temp_parent=ws.parent) as copy:
            assert (copy / "noeol.txt").read_bytes() == b"alpha\nbeta\ngamma\n"

    def test_offset_and_multiple_hunks(self, ws: Path) -> None:
        diff = "--- a/many.txt\n+++ b/many.txt\n@@ -3,2 +3,2 @@\n l5\n-l6\n+six\n@@ -15 +15 @@\n-l18\n+eighteen\n"
        with patched_copy(ws, diff, temp_parent=ws.parent) as copy:
            lines = (copy / "many.txt").read_text().splitlines()
            assert lines[5] == "six"
            assert lines[17] == "eighteen"
            assert len(lines) == 20

    def test_context_mismatch_fails_and_cleans(self, ws: Path, tmp_path: Path) -> None:
        before = set(tmp_path.iterdir())
        with pytest.raises(DelegateError) as ei:
            apply(ws, "--- a/many.txt\n+++ b/many.txt\n@@ -1 +1 @@\n-nope\n+x\n")
        assert ei.value.code is ErrorCode.VALIDATION_FAILED
        assert set(tmp_path.iterdir()) == before

    def test_hunks_out_of_order_fail(self, ws: Path) -> None:
        diff = "--- a/many.txt\n+++ b/many.txt\n@@ -10 +10 @@\n-l10\n+x\n@@ -2 +2 @@\n-l2\n+y\n"
        with pytest.raises(DelegateError):
            apply(ws, diff)

    def test_new_delete_rename_copy(self, ws: Path) -> None:
        diff = (
            "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+x = 1\n"
            "--- a/crlf.txt\n+++ /dev/null\n@@ -1,3 +0,0 @@\n-one\n-two\n-three\n"
            "diff --git a/src/app.py b/src/calc.py\nrename from src/app.py\nrename to src/calc.py\n"
            "diff --git a/many.txt b/copy.txt\ncopy from many.txt\ncopy to copy.txt\n"
        )
        with patched_copy(ws, diff, temp_parent=ws.parent) as copy:
            assert (copy / "pkg/new.py").read_bytes() == b"x = 1\n"
            assert not (copy / "crlf.txt").exists()
            assert not (copy / "src/app.py").exists()
            assert (copy / "src/calc.py").exists()
            assert (copy / "copy.txt").read_bytes() == (copy / "many.txt").read_bytes()

    @pytest.mark.parametrize(
        "diff",
        [
            "--- /dev/null\n+++ b/many.txt\n@@ -0,0 +1 @@\n+x\n",
            "--- a/crlf.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-one\n",
            "--- a/missing.txt\n+++ b/missing.txt\n@@ -1 +1 @@\n-a\n+b\n",
            "--- a/latin1.txt\n+++ b/latin1.txt\n@@ -1 +1 @@\n-x\n+y\n",
            "diff --git a/src/app.py b/many.txt\nrename from src/app.py\nrename to many.txt\n",
            "diff --git a/x.png b/x.png\nBinary files a/x.png and b/x.png differ\n",
            "diff --git a/l b/l\nnew file mode 120000\n--- /dev/null\n+++ b/l\n@@ -0,0 +1 @@\n+/etc\n",
        ],
    )
    def test_refused(self, ws: Path, diff: str) -> None:
        with pytest.raises(DelegateError) as ei:
            apply(ws, diff)
        assert ei.value.code is ErrorCode.VALIDATION_FAILED

    @pytest.mark.parametrize("path", ["../x", ".git/config", "C:/x"])
    def test_unsafe_paths_refused(self, ws: Path, path: str) -> None:
        with pytest.raises(DelegateError) as ei:
            apply(ws, f"--- /dev/null\n+++ {path}\n@@ -0,0 +1 @@\n+x\n")
        assert ei.value.code is ErrorCode.ACCESS_DENIED

    def test_accepts_patch_output_and_parsed(self, ws: Path) -> None:
        for patch in (PatchOutput(diff=SIMPLE), parse_unified_diff(SIMPLE)):
            with patched_copy(ws, patch, temp_parent=ws.parent) as copy:
                assert b"b + a" in (copy / "src/app.py").read_bytes()

    def test_root_must_be_dir(self, tmp_path: Path) -> None:
        with pytest.raises(DelegateError) as ei:
            apply_to_copy(tmp_path / "nope", SIMPLE)
        assert ei.value.code is ErrorCode.INVALID_INPUT

    def test_copy_limits(self, ws: Path) -> None:
        with pytest.raises(DelegateError) as ei:
            apply_to_copy(ws, SIMPLE, temp_parent=ws.parent, max_copy_files=1)
        assert ei.value.code is ErrorCode.RESOURCE_EXHAUSTED

    def test_remove_tree_handles_readonly(self, tmp_path: Path) -> None:
        d = tmp_path / "ro"
        write(d, {"a/b.txt": b"x"})
        (d / "a/b.txt").chmod(0o444)
        remove_tree(d)
        assert not d.exists()


class TestCheckPatch:
    def spec(self) -> WorkspaceSpec:
        return WorkspaceSpec(id="ws", root="/unused")

    def test_passes_with_context_hash(self, ws: Path) -> None:
        h = sha256_file(ws / "src/app.py")
        r = check_patch(PatchOutput(diff=SIMPLE), self.spec(), ws, base_hashes={"src/app.py": h})
        assert r.passed, r.checks
        assert r.parsed is not None
        assert [c.name for c in r.checks] == [
            "patch_size",
            "patch_binary",
            "patch_parse",
            "patch_limits",
            "patch_paths",
            "patch_forbidden",
            "patch_containment",
            "patch_base_hashes",
            "patch_applies",
        ]

    def test_patch_hash_overrides_context(self, ws: Path) -> None:
        h = sha256_file(ws / "src/app.py")
        out = PatchOutput(diff=SIMPLE, expected_hashes={"src/app.py": "0" * 64})
        r = check_patch(out, self.spec(), ws, base_hashes={"src/app.py": h})
        assert not r.passed

    def test_missing_hash(self, ws: Path) -> None:
        r = check_patch(PatchOutput(diff=SIMPLE), self.spec(), ws)
        failing = {c.name: c.detail for c in r.checks if not c.passed}
        assert "no base hash" in failing["patch_base_hashes"]

    def test_malformed_and_oversize(self, ws: Path) -> None:
        r = check_patch(PatchOutput(diff="garbage"), self.spec(), ws)
        assert [c.name for c in r.checks if not c.passed] == ["patch_parse"]
        r = check_patch(PatchOutput(diff=SIMPLE), self.spec(), ws, limits=PatchLimits(max_bytes=10))
        assert [c.name for c in r.checks if not c.passed] == ["patch_size"]

    def test_duplicate_sections(self, ws: Path) -> None:
        diff = SIMPLE + SIMPLE.replace("diff --git", "diff --git", 1)
        r = check_patch(PatchOutput(diff=diff), self.spec(), ws)
        assert any("more than one file section" in c.detail for c in r.checks)

    def test_details_bounded(self, ws: Path) -> None:
        diff = "".join(f"--- /dev/null\n+++ b/../x{i}\n@@ -0,0 +1 @@\n+x\n" for i in range(30))
        r = check_patch(PatchOutput(diff=diff), self.spec(), ws)
        paths = next(c for c in r.checks if c.name == "patch_paths")
        assert "+20 more" in paths.detail


class TestOverlap:
    def test_disjoint_ok(self) -> None:
        a = PatchOutput(diff="--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+x\n")
        b = PatchOutput(diff="--- /dev/null\n+++ b/b.py\n@@ -0,0 +1 @@\n+x\n")
        assert check_overlap([a, b]).passed

    def test_self_duplicates_are_not_overlap(self) -> None:
        p = parse_unified_diff(SIMPLE)
        assert check_overlap([p]).passed
