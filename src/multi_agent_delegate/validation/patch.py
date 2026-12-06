"""Unified diff parsing, safety checks and application to a temporary copy (spec §6 Flow E, §7).

Patches are proposals. Nothing in this module writes to a workspace: ``apply_to_copy`` copies
the tree into a fresh temporary directory and applies the diff there.

Safety rules enforced by ``check_patch``:

- size and shape limits (bytes, files, hunks, changed lines), checked before/after parsing;
- no binary patches (``GIT binary patch``, ``Binary files ... differ``, NUL bytes);
- every path (old and new side, including rename/copy sources and targets) is workspace-relative:
  no absolute/drive/UNC/device paths, no ``..``, no Windows aliasing tricks (trailing dot/space,
  ``:`` streams, reserved device names, 8.3 ``~N`` short names);
- no forbidden paths: ``WorkspaceSpec.secret_patterns``, ``extra_deny_patterns`` and ``.git``
  anywhere in the path (matched case-insensitively, on every path segment);
- only regular file modes (100644/100755): symlinks (120000) and gitlinks (160000) are rejected;
- no path passes through an existing symlink or junction, and no path resolves outside the root;
- optimistic concurrency: each modified/deleted/renamed file's current bytes must hash to the
  base hash the patch was written against; new files must not already exist.

Diff path convention: ``a/`` and ``b/`` prefixes are stripped when present (git style); otherwise
the path is taken as written. Quoted (C-escaped) paths are not supported and rejected.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from multi_agent_delegate.contracts import (
    DelegateError,
    ErrorCode,
    PatchOutput,
    ValidationCheck,
    WorkspaceSpec,
)

__all__ = [
    "ALWAYS_DENIED_PATTERNS",
    "DEFAULT_COPY_EXCLUDES",
    "DenyMatcher",
    "FilePatch",
    "Hunk",
    "HunkLine",
    "ParsedPatch",
    "PatchCheckResult",
    "PatchLimits",
    "apply_to_copy",
    "base_hash_problems",
    "check_overlap",
    "check_patch",
    "containment_problems",
    "dry_run_problems",
    "has_binary_markers",
    "limit_problems",
    "parse_unified_diff",
    "patched_copy",
    "path_problem",
    "remove_tree",
    "render_patch",
    "safety_problems",
    "sha256_file",
]

ALWAYS_DENIED_PATTERNS: tuple[str, ...] = (".git",)
DEFAULT_COPY_EXCLUDES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
    }
)
REGULAR_MODES = frozenset({"100644", "100755", "100664"})
#: Hard parser bound, independent of configured limits.
MAX_PARSE_BYTES = 8 * 1024 * 1024

_HUNK_RE = re.compile(r"^@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@(.*)$")
_BINARY_RE = re.compile(r"^(?:GIT binary patch|Binary files .* differ|Files .* differ)$", re.MULTILINE)
_MODE_RE = re.compile(r"^[0-7]{6}$")
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(10)}
    | {f"LPT{i}" for i in range(10)}
    | {"COM¹", "COM²", "COM³", "LPT¹", "LPT²", "LPT³"}
)
_WIN_BAD_CHARS = frozenset('<>"|?*:')
_MAX_LISTED = 10
_MAX_DETAIL = 3900

Op = Literal[" ", "-", "+"]


def _bad_diff(msg: str) -> DelegateError:
    return DelegateError(ErrorCode.BAD_OUTPUT, f"malformed diff: {msg}"[:300], retryable=True)


# ---------------------------------------------------------------- data model


@dataclass(frozen=True)
class HunkLine:
    op: Op
    text: str
    #: ``\ No newline at end of file`` followed this line.
    no_eol: bool = False


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: tuple[HunkLine, ...]
    section: str = ""

    @property
    def changed_lines(self) -> int:
        return sum(1 for ln in self.lines if ln.op != " ")


@dataclass(frozen=True)
class FilePatch:
    #: ``None`` means ``/dev/null`` (file is created).
    old_path: str | None
    #: ``None`` means ``/dev/null`` (file is deleted).
    new_path: str | None
    hunks: tuple[Hunk, ...] = ()
    old_mode: str | None = None
    new_mode: str | None = None
    rename: bool = False
    copy: bool = False
    binary: bool = False

    @property
    def is_new(self) -> bool:
        return self.old_path is None

    @property
    def is_delete(self) -> bool:
        return self.new_path is None

    @property
    def paths(self) -> tuple[str, ...]:
        out: list[str] = []
        for p in (self.old_path, self.new_path):
            if p is not None and p not in out:
                out.append(p)
        return tuple(out)

    @property
    def changed_lines(self) -> int:
        return sum(h.changed_lines for h in self.hunks)


@dataclass(frozen=True)
class ParsedPatch:
    files: tuple[FilePatch, ...]

    @property
    def touched_paths(self) -> tuple[str, ...]:
        seen: list[str] = []
        for f in self.files:
            for p in f.paths:
                if p not in seen:
                    seen.append(p)
        return tuple(seen)

    @property
    def hunk_count(self) -> int:
        return sum(len(f.hunks) for f in self.files)

    @property
    def changed_lines(self) -> int:
        return sum(f.changed_lines for f in self.files)


@dataclass(frozen=True)
class PatchLimits:
    max_files: int = 50
    max_hunks: int = 500
    max_changed_lines: int = 5000
    max_bytes: int = 1_000_000


# ---------------------------------------------------------------- parsing


def _diff_path(raw: str, prefix: str) -> str | None:
    value = raw.split("\t", 1)[0]
    if value.startswith('"'):
        raise _bad_diff("quoted paths are not supported")
    value = value.rstrip("\r")
    if value == "/dev/null":
        return None
    if not value:
        raise _bad_diff("empty path in file header")
    return value.removeprefix(prefix)


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    if rest.startswith('"'):
        raise _bad_diff("quoted paths are not supported")
    if not rest.startswith("a/"):
        return None, None
    idxs = [m.start() for m in re.finditer(" b/", rest)]
    for i in idxs:
        a, b = rest[2:i], rest[i + 3 :]
        if a == b:
            return a, b
    if idxs:
        return rest[2 : idxs[0]], rest[idxs[0] + 3 :]
    return None, None


@dataclass
class _Builder:
    git: bool = False
    git_old: str | None = None
    git_new: str | None = None
    have_header: bool = False
    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = field(default_factory=list)
    old_mode: str | None = None
    new_mode: str | None = None
    new_file: bool = False
    deleted: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    binary: bool = False

    def build(self) -> FilePatch:
        if self.have_header:
            old, new = self.old_path, self.new_path
        elif self.rename_from is not None or self.copy_from is not None:
            old = self.rename_from if self.rename_from is not None else self.copy_from
            new = self.rename_to if self.rename_to is not None else self.copy_to
        else:
            old, new = self.git_old, self.git_new
        if self.new_file:
            old = None
        if self.deleted:
            new = None
        if old is None and new is None:
            raise _bad_diff("file section has no usable path")
        for mode in (self.old_mode, self.new_mode):
            if mode is not None and not _MODE_RE.match(mode):
                raise _bad_diff("invalid file mode")
        return FilePatch(
            old_path=old,
            new_path=new,
            hunks=tuple(self.hunks),
            old_mode=self.old_mode,
            new_mode=self.new_mode,
            rename=self.rename_from is not None,
            copy=self.copy_from is not None,
            binary=self.binary,
        )


def parse_unified_diff(text: str) -> ParsedPatch:
    """Parse a (git-style or plain) unified diff. Raises ``DelegateError(BAD_OUTPUT,
    retryable=True)`` on malformed input; never any other exception. Text outside file sections
    (prose before the first header) is ignored; hunk bodies must match their header counts."""
    if len(text) > MAX_PARSE_BYTES:
        raise _bad_diff("diff too large to parse")
    lines = [ln.removesuffix("\r") for ln in text.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    files: list[FilePatch] = []
    cur: _Builder | None = None
    i = 0
    n = len(lines)

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            files.append(cur.build())
        cur = None

    while i < n:
        line = lines[i]
        if line.startswith("diff --git "):
            flush()
            cur = _Builder(git=True)
            cur.git_old, cur.git_new = _git_header_paths(line[len("diff --git ") :])
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < n and lines[i + 1].startswith("+++ "):
            if cur is None or cur.have_header or cur.hunks:
                flush()
                cur = _Builder()
            cur.old_path = _diff_path(line[4:], "a/")
            cur.new_path = _diff_path(lines[i + 1][4:], "b/")
            cur.have_header = True
            i += 2
            continue
        if line.startswith("@@"):
            if cur is None or not cur.have_header:
                raise _bad_diff("hunk without ---/+++ file header")
            hunk, i = _parse_hunk(lines, i)
            cur.hunks.append(hunk)
            continue
        if _BINARY_RE.match(line):
            if cur is None:
                cur = _Builder()
                cur.git_old = cur.git_new = "<binary>"
            cur.binary = True
            i += 1
            continue
        if cur is not None and cur.git and not cur.have_header:
            _git_extended_header(cur, line)
        i += 1
    flush()
    if not files:
        raise _bad_diff("no file sections found")
    return ParsedPatch(files=tuple(files))


def _git_extended_header(cur: _Builder, line: str) -> None:
    def value(prefix: str) -> str:
        v = line[len(prefix) :]
        if v.startswith('"'):
            raise _bad_diff("quoted paths are not supported")
        if not v:
            raise _bad_diff(f"empty value in '{prefix.strip()}' header")
        return v

    if line.startswith("old mode "):
        cur.old_mode = line[9:].strip()
    elif line.startswith("new mode "):
        cur.new_mode = line[9:].strip()
    elif line.startswith("new file mode "):
        cur.new_file = True
        cur.new_mode = line[14:].strip()
    elif line.startswith("deleted file mode "):
        cur.deleted = True
        cur.old_mode = line[18:].strip()
    elif line.startswith("rename from "):
        cur.rename_from = value("rename from ")
    elif line.startswith("rename to "):
        cur.rename_to = value("rename to ")
    elif line.startswith("copy from "):
        cur.copy_from = value("copy from ")
    elif line.startswith("copy to "):
        cur.copy_to = value("copy to ")
    # index / similarity index / anything else: ignored


def _parse_hunk(lines: list[str], i: int) -> tuple[Hunk, int]:
    m = _HUNK_RE.match(lines[i])
    if not m:
        raise _bad_diff("invalid hunk header")
    old_start = int(m.group(1))
    old_len = int(m.group(2)) if m.group(2) is not None else 1
    new_start = int(m.group(3))
    new_len = int(m.group(4)) if m.group(4) is not None else 1
    if (old_len > 0 and old_start == 0) or (new_len > 0 and new_start == 0):
        raise _bad_diff("hunk starts at line 0 with a non-empty range")
    i += 1
    old_rem, new_rem = old_len, new_len
    body: list[HunkLine] = []
    n = len(lines)
    while old_rem > 0 or new_rem > 0:
        if i >= n:
            raise _bad_diff("hunk is shorter than its header says")
        line = lines[i]
        op = line[:1] or " "  # tolerate context lines whose single space was stripped
        if op == "\\":
            if not body:
                raise _bad_diff("'\\ No newline' marker before any line")
            body[-1] = HunkLine(body[-1].op, body[-1].text, no_eol=True)
            i += 1
            continue
        if op == " ":
            old_rem -= 1
            new_rem -= 1
        elif op == "-":
            old_rem -= 1
        elif op == "+":
            new_rem -= 1
        else:
            raise _bad_diff("unexpected line inside hunk")
        if old_rem < 0 or new_rem < 0:
            raise _bad_diff("hunk is longer than its header says")
        body.append(HunkLine(op, line[1:]))  # type: ignore[arg-type]
        i += 1
    while i < n and lines[i].startswith("\\") and body:
        body[-1] = HunkLine(body[-1].op, body[-1].text, no_eol=True)
        i += 1
    return Hunk(old_start, old_len, new_start, new_len, tuple(body), m.group(5)), i


def render_patch(patch: ParsedPatch) -> str:
    """Render back to git-style unified diff text (inverse of ``parse_unified_diff`` for patches
    without binary sections)."""
    out: list[str] = []
    for f in patch.files:
        a = f.old_path if f.old_path is not None else f.new_path
        b = f.new_path if f.new_path is not None else f.old_path
        out.append(f"diff --git a/{a} b/{b}")
        if f.is_new:
            if f.new_mode:
                out.append(f"new file mode {f.new_mode}")
        elif f.is_delete:
            if f.old_mode:
                out.append(f"deleted file mode {f.old_mode}")
        else:
            if f.old_mode:
                out.append(f"old mode {f.old_mode}")
            if f.new_mode:
                out.append(f"new mode {f.new_mode}")
        if f.rename:
            out += [f"rename from {f.old_path}", f"rename to {f.new_path}"]
        if f.copy:
            out += [f"copy from {f.old_path}", f"copy to {f.new_path}"]
        if f.binary:
            out.append(f"Binary files a/{a} and b/{b} differ")
        if f.hunks:
            out.append("--- /dev/null" if f.old_path is None else f"--- a/{f.old_path}")
            out.append("+++ /dev/null" if f.new_path is None else f"+++ b/{f.new_path}")
        for h in f.hunks:
            out.append(f"@@ -{h.old_start},{h.old_len} +{h.new_start},{h.new_len} @@{h.section}")
            for ln in h.lines:
                out.append(ln.op + ln.text)
                if ln.no_eol:
                    out.append("\\ No newline at end of file")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- path policy


def _split(path: str) -> list[str]:
    return [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]


def path_problem(path: str) -> str | None:
    """Syntactic workspace-relative path policy. Returns a reason, or ``None`` if acceptable."""
    if not path or len(path) > 1024:
        return "path is empty or too long"
    if any(ord(c) < 32 or ord(c) == 127 for c in path):
        return "path contains control characters"
    norm = path.replace("\\", "/")
    if norm.startswith("/"):
        return "absolute, UNC or device path"
    if re.match(r"^[A-Za-z]:", norm):
        return "drive-qualified path"
    parts = _split(norm)
    if not parts:
        return "path has no components"
    for seg in parts:
        if seg == "..":
            return "path traversal ('..')"
        if any(c in _WIN_BAD_CHARS for c in seg):
            return "path segment contains a character reserved on Windows"
        if seg.endswith((".", " ")) or seg.startswith(" "):
            return "path segment has a leading space or trailing dot/space (Windows aliasing)"
        if seg.split(".", 1)[0].upper().rstrip() in _RESERVED:
            return "path uses a reserved Windows device name"
        if re.search(r"~\d", seg):
            return "path segment looks like an 8.3 short name"
    return None


def _glob_to_regex(pattern: str) -> str:
    pat = pattern.replace("\\", "/").strip("/")
    out: list[str] = []
    i = 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out.append("(?:[^/]*/)*")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "[" and (j := pat.find("]", i + 2)) != -1:
            body = pat[i + 1 : j]
            neg = body.startswith(("!", "^"))
            body = body[1:] if neg else body
            out.append("[" + ("^" if neg else "") + body.replace("\\", "\\\\") + "]")
            i = j + 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    # Unanchored on directory boundaries: a pattern matches at any depth and denies everything
    # below a matching directory.
    return "(?:.*/)?" + "".join(out) + "(?:/.*)?"


class DenyMatcher:
    """Case-insensitive glob deny-list. Patterns without ``/`` match any single path segment;
    patterns with ``/`` match a run of segments at any depth; ``**`` spans directories. A match on
    a directory denies everything below it."""

    def __init__(self, patterns: Sequence[str]) -> None:
        self.patterns = tuple(dict.fromkeys((*ALWAYS_DENIED_PATTERNS, *patterns)))
        self._compiled = [(p, re.compile(_glob_to_regex(p), re.IGNORECASE | re.DOTALL)) for p in self.patterns if p]

    @classmethod
    def for_workspace(cls, workspace: WorkspaceSpec) -> DenyMatcher:
        return cls((*workspace.secret_patterns, *workspace.extra_deny_patterns))

    def match(self, path: str) -> str | None:
        """Return the first matching pattern, or ``None``."""
        rel = "/".join(_split(path))
        for pat, rx in self._compiled:
            if rx.fullmatch(rel):
                return pat
        return None


# ---------------------------------------------------------------- checks


def has_binary_markers(text: str) -> bool:
    return "\x00" in text or bool(_BINARY_RE.search(text))


def _fmt(problems: Sequence[str]) -> str:
    shown = list(problems[:_MAX_LISTED])
    detail = "; ".join(shown)
    if len(problems) > len(shown):
        detail += f"; +{len(problems) - len(shown)} more"
    return detail[:_MAX_DETAIL]


def _show(path: str) -> str:
    return repr(path[:120])


def limit_problems(parsed: ParsedPatch, limits: PatchLimits) -> list[str]:
    problems: list[str] = []
    if len(parsed.files) > limits.max_files:
        problems.append(f"{len(parsed.files)} files > limit {limits.max_files}")
    if parsed.hunk_count > limits.max_hunks:
        problems.append(f"{parsed.hunk_count} hunks > limit {limits.max_hunks}")
    if parsed.changed_lines > limits.max_changed_lines:
        problems.append(f"{parsed.changed_lines} changed lines > limit {limits.max_changed_lines}")
    return problems


def safety_problems(parsed: ParsedPatch, deny: DenyMatcher) -> tuple[list[str], list[str]]:
    """``(path_problems, forbidden_problems)`` for every path on both sides of every file."""
    path_issues: list[str] = []
    forbidden: list[str] = []
    seen: set[str] = set()
    for f in parsed.files:
        mine: set[str] = set()
        if f.binary:
            path_issues.append(f"{_show(f.paths[0])}: binary patch")
        for mode in (f.old_mode, f.new_mode):
            if mode is not None and mode not in REGULAR_MODES:
                kind = "symlink" if mode == "120000" else "gitlink" if mode == "160000" else "unsupported"
                path_issues.append(f"{_show(f.paths[0])}: {kind} file mode {mode}")
        for p in f.paths:
            reason = path_problem(p)
            if reason:
                path_issues.append(f"{_show(p)}: {reason}")
                continue
            pat = deny.match(p)
            if pat:
                forbidden.append(f"{_show(p)}: matches forbidden pattern {pat!r}")
            key = "/".join(_split(p)).casefold()
            if key in seen:
                path_issues.append(f"{_show(p)}: touched by more than one file section")
            mine.add(key)
        seen |= mine
    return path_issues, forbidden


def containment_problems(parsed: ParsedPatch, root: Path) -> list[str]:
    """Reject paths that pass through an existing symlink/junction or resolve outside ``root``."""
    problems: list[str] = []
    real_root = Path(os.path.realpath(root))
    for p in parsed.touched_paths:
        if path_problem(p):
            continue  # reported by safety_problems
        cur = real_root
        for seg in _split(p):
            cur = cur / seg
            if cur.is_symlink() or os.path.isjunction(cur):
                problems.append(f"{_show(p)}: passes through a symlink or junction")
                break
            if not cur.exists():
                break
        else:
            if not Path(os.path.realpath(real_root / p)).is_relative_to(real_root):
                problems.append(f"{_show(p)}: resolves outside the workspace")
    return problems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_hash_problems(parsed: ParsedPatch, root: Path, base_hashes: Mapping[str, str]) -> list[str]:
    """Optimistic conflict detection against the *current* workspace bytes."""
    hashes = {"/".join(_split(k)).casefold(): v for k, v in base_hashes.items()}
    problems: list[str] = []
    for f in parsed.files:
        if f.is_new:
            assert f.new_path is not None
            if (root / f.new_path).exists():
                problems.append(f"{_show(f.new_path)}: new file already exists")
            continue
        assert f.old_path is not None
        src = root / f.old_path
        if not src.is_file():
            problems.append(f"{_show(f.old_path)}: file to modify does not exist")
            continue
        expected = hashes.get("/".join(_split(f.old_path)).casefold())
        if expected is None:
            problems.append(f"{_show(f.old_path)}: no base hash for modified file")
        elif sha256_file(src) != expected:
            problems.append(f"{_show(f.old_path)}: stale base (current content hash differs)")
        if (f.rename or f.copy) and f.new_path is not None:
            same = "/".join(_split(f.new_path)).casefold() == "/".join(_split(f.old_path)).casefold()
            if not same and (root / f.new_path).exists():
                problems.append(f"{_show(f.new_path)}: rename/copy target already exists")
    return problems


@dataclass(frozen=True)
class PatchCheckResult:
    parsed: ParsedPatch | None
    checks: tuple[ValidationCheck, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def _check(name: str, problems: Sequence[str]) -> ValidationCheck:
    return ValidationCheck(name=name, passed=not problems, detail=_fmt(problems))


def check_patch(
    patch: PatchOutput,
    workspace: WorkspaceSpec,
    root: Path,
    *,
    base_hashes: Mapping[str, str] | None = None,
    limits: PatchLimits | None = None,
) -> PatchCheckResult:
    """Run every static safety check on ``patch`` against workspace ``root`` (read-only).

    ``base_hashes`` supplements ``patch.expected_hashes`` (e.g. the hashes of the context the model
    was shown); when both name a file the patch's own value must still match the current bytes.
    Check names: patch_size, patch_binary, patch_parse, patch_limits, patch_paths, patch_forbidden,
    patch_containment, patch_base_hashes, patch_applies.
    """
    limits = limits or PatchLimits()
    size = len(patch.diff.encode("utf-8", "surrogatepass"))
    checks = [
        _check("patch_size", [f"{size} bytes > limit {limits.max_bytes}"] if size > limits.max_bytes else []),
        _check("patch_binary", ["binary patch content is not allowed"] if has_binary_markers(patch.diff) else []),
    ]
    if not all(c.passed for c in checks):
        return PatchCheckResult(None, tuple(checks))
    try:
        parsed = parse_unified_diff(patch.diff)
    except DelegateError as e:
        checks.append(_check("patch_parse", [e.safe_message]))
        return PatchCheckResult(None, tuple(checks))
    checks.append(_check("patch_parse", []))
    checks.append(_check("patch_limits", limit_problems(parsed, limits)))
    path_issues, forbidden = safety_problems(parsed, DenyMatcher.for_workspace(workspace))
    checks.append(_check("patch_paths", path_issues))
    checks.append(_check("patch_forbidden", forbidden))
    if path_issues or forbidden:
        return PatchCheckResult(parsed, tuple(checks))
    contained = containment_problems(parsed, root)
    checks.append(_check("patch_containment", contained))
    if contained:
        return PatchCheckResult(parsed, tuple(checks))
    merged = dict(base_hashes or {})
    merged.update(patch.expected_hashes)
    base_check = _check("patch_base_hashes", base_hash_problems(parsed, root, merged))
    checks.append(base_check)
    if not base_check.passed:
        return PatchCheckResult(parsed, tuple(checks))
    checks.append(_check("patch_applies", dry_run_problems(parsed, root)))
    return PatchCheckResult(parsed, tuple(checks))


def check_overlap(patches: Sequence[ParsedPatch | PatchOutput]) -> ValidationCheck:
    """Flow E: parallel jobs never write the same file. Fails if any path (either side of any
    file section, compared case-insensitively) is touched by more than one patch."""
    owner: dict[str, int] = {}
    problems: list[str] = []
    for idx, p in enumerate(patches):
        parsed = parse_unified_diff(p.diff) if isinstance(p, PatchOutput) else p
        for path in parsed.touched_paths:
            key = "/".join(_split(path)).casefold()
            if key in owner and owner[key] != idx:
                problems.append(f"{_show(path)}: touched by patch {owner[key]} and patch {idx}")
            else:
                owner[key] = idx
    return _check("patch_overlap", problems)


# ---------------------------------------------------------------- application (temp copy only)


def _force_remove(func: object, path: str, exc: BaseException) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, stat.S_IWRITE)
        if os.path.isdir(path) and not os.path.islink(path):
            os.rmdir(path)
        else:
            os.unlink(path)


def remove_tree(path: Path) -> None:
    """Best-effort recursive delete that copes with read-only files on Windows."""
    shutil.rmtree(path, onexc=_force_remove)


def _copy_workspace(src: Path, dst: Path, excludes: frozenset[str], max_bytes: int, max_files: int) -> None:
    lowered = {e.casefold() for e in excludes}
    total = 0
    count = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        base = Path(dirpath)
        keep: list[str] = []
        for d in dirnames:
            full = base / d
            if d.casefold() in lowered or full.is_symlink() or os.path.isjunction(full):
                continue
            keep.append(d)
        dirnames[:] = keep
        rel = base.relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            full = base / name
            if full.is_symlink() or not full.is_file():
                continue  # never copy links: they could point outside the workspace
            count += 1
            total += full.stat().st_size
            if count > max_files or total > max_bytes:
                raise DelegateError(ErrorCode.RESOURCE_EXHAUSTED, "workspace too large to copy for validation")
            shutil.copyfile(full, dst / rel / name, follow_symlinks=False)


def _split_lines(text: str) -> list[tuple[str, str]]:
    parts = text.split("\n")
    out: list[tuple[str, str]] = []
    for part in parts[:-1]:
        if part.endswith("\r"):
            out.append((part[:-1], "\r\n"))
        else:
            out.append((part, "\n"))
    if parts[-1]:
        out.append((parts[-1], ""))
    return out


def _find(lines: list[tuple[str, str]], old: list[str], want: int, lo: int) -> int | None:
    if not old:
        return min(max(want, lo), len(lines))
    best: int | None = None
    for idx in range(lo, len(lines) - len(old) + 1):
        if all(lines[idx + k][0] == old[k] for k in range(len(old))) and (
            best is None or abs(idx - want) < abs(best - want)
        ):
            best = idx
    return best


def _apply_hunks(text: str, hunks: Sequence[Hunk], label: str) -> str:
    lines = _split_lines(text)
    crlf = sum(1 for _, e in lines if e == "\r\n")
    eol = "\r\n" if crlf * 2 > len(lines) else "\n"
    out: list[tuple[str, str]] = []
    pos = 0
    for n, h in enumerate(hunks, 1):
        old = [ln.text for ln in h.lines if ln.op != "+"]
        want = h.old_start - 1 if h.old_len > 0 else h.old_start
        idx = _find(lines, old, want, pos)
        if idx is None:
            raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: hunk {n} of {label}")
        out.extend(lines[pos:idx])
        k = idx
        for ln in h.lines:
            if ln.op == " ":
                out.append(lines[k])
                k += 1
            elif ln.op == "-":
                k += 1
            else:
                out.append((ln.text, "" if ln.no_eol else eol))
        pos = k
    out.extend(lines[pos:])
    fixed = [(c, e or eol) for c, e in out[:-1]] + out[-1:]
    return "".join(c + e for c, e in fixed)


def _inside(root: Path, rel: str) -> Path:
    target = root / rel
    if not Path(os.path.realpath(target)).is_relative_to(Path(os.path.realpath(root))):
        raise DelegateError(ErrorCode.ACCESS_DENIED, "patch path escapes the temporary copy")
    return target


def _read_text(path: Path, label: str) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError as e:
        raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: {label} is missing") from e
    except UnicodeDecodeError as e:
        raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: {label} is not UTF-8") from e


def _apply_file(root: Path, f: FilePatch) -> None:
    label = _show(f.paths[-1])
    if f.binary or any(m is not None and m not in REGULAR_MODES for m in (f.old_mode, f.new_mode)):
        raise DelegateError(ErrorCode.VALIDATION_FAILED, f"refusing binary/non-regular patch for {label}")
    if f.is_new:
        assert f.new_path is not None
        dst = _inside(root, f.new_path)
        if dst.exists():
            raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: {label} already exists")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_apply_hunks("", f.hunks, label).encode("utf-8"))
        return
    assert f.old_path is not None
    src = _inside(root, f.old_path)
    result = _apply_hunks(_read_text(src, label), f.hunks, label)
    if f.is_delete:
        if result:
            raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: delete of {label} is partial")
        src.unlink()
        return
    assert f.new_path is not None
    dst = _inside(root, f.new_path)
    if (f.rename or f.copy) and dst != src:
        if dst.exists():
            raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch does not apply: {label} already exists")
        dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(result.encode("utf-8"))
    if f.rename and dst != src:
        src.unlink()


def dry_run_problems(parsed: ParsedPatch, root: Path) -> list[str]:
    """Replay every file section in memory against the current bytes under ``root`` (read-only:
    never writes, copies or runs anything) and return one human-readable problem per section that
    would not apply."""
    virtual: dict[str, str | None] = {}

    def key(path: str) -> str:
        return "/".join(_split(path)).casefold()

    def current(rel: str, label: str) -> str | None:
        k = key(rel)
        if k in virtual:
            return virtual[k]
        p = root / rel
        return _read_text(p, label) if p.is_file() else None

    problems: list[str] = []
    for f in parsed.files:
        label = _show(f.paths[-1])
        try:
            if f.binary or any(m is not None and m not in REGULAR_MODES for m in (f.old_mode, f.new_mode)):
                problems.append(f"refusing binary/non-regular patch for {label}")
                continue
            if f.is_new:
                assert f.new_path is not None
                if current(f.new_path, label) is not None:
                    problems.append(f"patch does not apply: {label} already exists")
                else:
                    virtual[key(f.new_path)] = _apply_hunks("", f.hunks, label)
                continue
            assert f.old_path is not None
            text = current(f.old_path, label)
            if text is None:
                problems.append(f"patch does not apply: {label} is missing")
                continue
            result = _apply_hunks(text, f.hunks, label)
            if f.is_delete:
                if result:
                    problems.append(f"patch does not apply: delete of {label} is partial")
                else:
                    virtual[key(f.old_path)] = None
                continue
            assert f.new_path is not None
            old_k, new_k = key(f.old_path), key(f.new_path)
            if (f.rename or f.copy) and new_k != old_k:
                if current(f.new_path, label) is not None:
                    problems.append(f"patch does not apply: {label} already exists")
                else:
                    virtual[new_k] = result
                    if f.rename:
                        virtual[old_k] = None
            else:
                virtual[new_k] = result
        except DelegateError as e:
            problems.append(e.safe_message)
            continue
    return problems


def apply_to_copy(
    workspace_root: Path,
    patch: ParsedPatch | PatchOutput | str,
    *,
    excludes: frozenset[str] = DEFAULT_COPY_EXCLUDES,
    temp_parent: Path | None = None,
    deny: DenyMatcher | None = None,
    limits: PatchLimits | None = None,
    max_copy_bytes: int = 1024 * 1024 * 1024,
    max_copy_files: int = 200_000,
) -> Path:
    """Copy ``workspace_root`` (minus ``excludes`` directories, symlinks and junctions) into a fresh
    temporary directory and apply ``patch`` there with exact context matching (hunks may sit at
    a different line offset but their content must match exactly; no fuzz). Returns the copy's
    root; the caller removes it with ``remove_tree``. The original tree is only ever read.

    Every path is re-checked here against the syntactic policy and ``deny`` (default: ``.git``
    only; pass ``DenyMatcher.for_workspace(ws)`` for the full list) as defence in depth.
    Raises ``DelegateError``: BAD_OUTPUT (malformed diff), ACCESS_DENIED (unsafe path),
    VALIDATION_FAILED (does not apply), RESOURCE_EXHAUSTED (workspace too large).
    On error the temporary copy is removed.
    """
    if isinstance(patch, str):
        parsed = parse_unified_diff(patch)
    elif isinstance(patch, PatchOutput):
        parsed = parse_unified_diff(patch.diff)
    else:
        parsed = patch
    deny = deny or DenyMatcher(())
    over = limit_problems(parsed, limits or PatchLimits())
    if over:
        raise DelegateError(ErrorCode.VALIDATION_FAILED, f"patch exceeds limits: {over[0]}")
    for p in parsed.touched_paths:
        if path_problem(p) or deny.match(p):
            raise DelegateError(ErrorCode.ACCESS_DENIED, f"unsafe or forbidden patch path {_show(p)}")
    src = Path(os.path.realpath(workspace_root))
    if not src.is_dir():
        raise DelegateError(ErrorCode.INVALID_INPUT, "workspace root is not a directory")
    tmp = Path(tempfile.mkdtemp(prefix="ld-validate-", dir=temp_parent))
    try:
        _copy_workspace(src, tmp, excludes, max_copy_bytes, max_copy_files)
        for f in parsed.files:
            _apply_file(tmp, f)
    except BaseException:
        remove_tree(tmp)
        raise
    return tmp


@contextlib.contextmanager
def patched_copy(
    workspace_root: Path,
    patch: ParsedPatch | PatchOutput | str,
    *,
    excludes: frozenset[str] = DEFAULT_COPY_EXCLUDES,
    temp_parent: Path | None = None,
    deny: DenyMatcher | None = None,
) -> Iterator[Path]:
    """Context-manager form of ``apply_to_copy`` that always removes the copy."""
    path = apply_to_copy(workspace_root, patch, excludes=excludes, temp_parent=temp_parent, deny=deny)
    try:
        yield path
    finally:
        remove_tree(path)
