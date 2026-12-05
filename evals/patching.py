"""Minimal, dependency-free unified-diff parser and applier for scoring patch proposals.

The applier only ever writes below an explicit root directory (a temporary copy of a fixture
workspace). Paths are checked syntactically *and* after resolution; anything absolute, with a drive
letter, a UNC prefix or ``..`` is refused before a single byte is written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
DEV_NULL = "/dev/null"


class PatchError(ValueError):
    """The diff is malformed, unsafe, or does not apply to the base tree."""


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    #: Lines including their one-character prefix (' ', '-', '+'), without newline.
    lines: tuple[str, ...]
    #: True if the last old/new line of this hunk had "\ No newline at end of file".
    old_no_newline: bool = False
    new_no_newline: bool = False


@dataclass(frozen=True)
class FilePatch:
    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...] = field(default_factory=tuple)

    @property
    def target(self) -> str:
        path = self.new_path if self.new_path is not None else self.old_path
        assert path is not None
        return path


def _clean_header_path(raw: str) -> str | None:
    path = raw.split("\t", 1)[0].strip()
    if path.startswith('"') and path.endswith('"') and len(path) >= 2:
        path = path[1:-1]
    if path == DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def parse_unified_diff(text: str) -> list[FilePatch]:
    """Parse a (git-style or plain) unified diff. Raises PatchError when malformed or empty."""
    lines = text.replace("\r\n", "\n").split("\n")
    patches: list[FilePatch] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("--- "):
            i += 1
            continue
        if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
            raise PatchError("'---' header without matching '+++' header")
        old_path = _clean_header_path(line[4:])
        new_path = _clean_header_path(lines[i + 1][4:])
        if old_path is None and new_path is None:
            raise PatchError("both sides of a file header are /dev/null")
        i += 2
        hunks: list[Hunk] = []
        while i < len(lines) and lines[i].startswith("@@"):
            m = _HUNK_RE.match(lines[i])
            if m is None:
                raise PatchError(f"malformed hunk header: {lines[i][:80]!r}")
            old_start, new_start = int(m.group(1)), int(m.group(3))
            old_len = int(m.group(2)) if m.group(2) is not None else 1
            new_len = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            body: list[str] = []
            seen_old = seen_new = 0
            old_nn = new_nn = False
            while i < len(lines) and (seen_old < old_len or seen_new < new_len):
                bl = lines[i]
                if bl.startswith("\\"):
                    i += 1
                    continue
                if bl == "":
                    # Some generators drop the single space on empty context lines.
                    bl = " "
                tag = bl[0]
                if tag not in " -+":
                    raise PatchError(f"unexpected line in hunk: {bl[:80]!r}")
                body.append(bl)
                if tag in " -":
                    seen_old += 1
                if tag in " +":
                    seen_new += 1
                i += 1
                if i < len(lines) and lines[i].startswith("\\"):
                    if tag == "-":
                        old_nn = True
                    elif tag == "+":
                        new_nn = True
                    else:
                        old_nn = new_nn = True
                    i += 1
            if seen_old != old_len or seen_new != new_len:
                raise PatchError("hunk line counts do not match its header")
            hunks.append(Hunk(old_start, old_len, new_start, new_len, tuple(body), old_nn, new_nn))
        if not hunks:
            raise PatchError(f"file header for {new_path or old_path!r} has no hunks")
        patches.append(FilePatch(old_path, new_path, tuple(hunks)))
    if not patches:
        raise PatchError("no file patches found in diff")
    return patches


def is_safe_relative(path: str) -> bool:
    """Syntactic workspace-relative check (no absolute/drive/UNC/device paths, no ``..``)."""
    if not path or "\x00" in path:
        return False
    norm = path.replace("\\", "/")
    if norm.startswith("/") or _DRIVE_RE.match(norm) or norm.startswith("~"):
        return False
    parts = PurePosixPath(norm).parts
    return all(p not in ("..", "") for p in parts) and ":" not in norm


def normalize(path: str) -> str:
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def touched_paths(patches: list[FilePatch]) -> list[str]:
    out: list[str] = []
    for p in patches:
        for side in (p.old_path, p.new_path):
            if side is not None and side not in out:
                out.append(side)
    return out


def _split(text: str) -> tuple[list[str], bool]:
    if text == "":
        return [], True
    ends_nl = text.endswith("\n")
    body = text[:-1] if ends_nl else text
    return body.split("\n"), ends_nl


def _find(lines: list[str], needle: list[str], hint: int) -> int:
    if not needle:
        return min(max(hint, 0), len(lines))
    n = len(needle)
    candidates = [hint] + [hint + d for k in range(1, len(lines) + 1) for d in (-k, k)]
    for start in candidates:
        if 0 <= start <= len(lines) - n and lines[start : start + n] == needle:
            return start
    raise PatchError("hunk context does not match the base file")


def _apply_file(original: str | None, fp: FilePatch) -> str | None:
    lines, ends_nl = _split(original or "")
    offset = 0
    for h in fp.hunks:
        old = [ln[1:] for ln in h.lines if ln[0] in " -"]
        new = [ln[1:] for ln in h.lines if ln[0] in " +"]
        hint = (h.old_start - 1 if h.old_len else h.old_start) + offset
        at = _find(lines, old, hint)
        lines[at : at + len(old)] = new
        offset += len(new) - len(old)
        if h.new_no_newline:
            ends_nl = False
        elif h.old_no_newline:
            ends_nl = True
    if fp.new_path is None:
        return None
    if not lines:
        return ""
    return "\n".join(lines) + ("\n" if ends_nl else "")


def apply_patches(root: Path, patches: list[FilePatch]) -> list[str]:
    """Apply to files below ``root`` (all-or-nothing in memory, then written). Returns the
    workspace-relative paths written or deleted."""
    root = root.resolve()
    staged: dict[str, str | None] = {}
    for fp in patches:
        for side in (fp.old_path, fp.new_path):
            if side is not None and not is_safe_relative(side):
                raise PatchError(f"unsafe path in patch: {side!r}")
        target = normalize(fp.target)
        dest = (root / target).resolve()
        if not dest.is_relative_to(root):
            raise PatchError(f"path escapes workspace: {target!r}")
        if fp.old_path is None:
            if dest.exists() or target in staged:
                raise PatchError(f"new file already exists: {target!r}")
            base: str | None = None
        else:
            src = normalize(fp.old_path)
            if src in staged:
                base = staged[src]
            elif (root / src).is_file():
                base = (root / src).read_text(encoding="utf-8")
            else:
                raise PatchError(f"patched file does not exist: {src!r}")
        staged[target] = _apply_file(base, fp)
    for rel, content in staged.items():
        dest = root / rel
        if content is None:
            dest.unlink(missing_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")
    return list(staged)
