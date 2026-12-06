"""Workspace registry and path policy (spec §7).

Every requested path is treated as hostile input even though ``TaskRequest`` already performs a
syntactic check. Resolution only uses ``lstat``/``realpath``: no file content is read here.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass

from multi_agent_delegate.contracts import DelegateError, ErrorCode, WorkspaceSpec

FILE_ATTRIBUTE_REPARSE_POINT = 0x400
MAX_PATH_CHARS = 1024

_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
    | {f"{p}{d}" for p in ("COM", "LPT") for d in "0123456789¹²³"}
)
#: Characters Windows forbids in names (``:`` is handled separately: drives and ADS).
_FORBIDDEN_CHARS = frozenset('<>"|?*') | frozenset(chr(i) for i in range(32))
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _show(path: str) -> str:
    """Bounded representation of user input for error messages (never an absolute host path)."""
    r = repr(path)
    return r if len(r) <= 120 else r[:117] + "..."


def _denied(why: str, path: str) -> DelegateError:
    return DelegateError(ErrorCode.ACCESS_DENIED, f"path not permitted ({why}): {_show(path)}")


def is_reserved_name(component: str) -> bool:
    """Windows reserved device names, with or without extension (``NUL``, ``nul.txt``, ``COM1 .x``)."""
    return component.split(".", 1)[0].rstrip(" ").upper() in _RESERVED_NAMES


def normalize_relative_path(path: str) -> str:
    """Return the canonical ``a/b/c`` form of a workspace-relative path or raise.

    ACCESS_DENIED: NUL, absolute/UNC/device/drive paths, ``..``, ADS (``:``), forbidden characters,
    reserved device names, trailing dots/spaces. INVALID_INPUT: empty or refers to the root.
    """
    if not isinstance(path, str) or not path:
        raise DelegateError(ErrorCode.INVALID_INPUT, "empty path")
    if len(path) > MAX_PATH_CHARS:
        raise _denied("too long", path)
    if "\x00" in path:
        raise _denied("NUL byte", path)
    s = path.replace("\\", "/")
    if s.startswith("/"):
        raise _denied("absolute, UNC or device path", path)
    if _DRIVE_RE.match(s):
        raise _denied("drive letter", path)
    parts: list[str] = []
    for comp in s.split("/"):
        if comp in ("", "."):
            continue
        if comp == "..":
            raise _denied("traversal", path)
        if ":" in comp:
            raise _denied("alternate data stream or drive", path)
        if any(c in _FORBIDDEN_CHARS for c in comp):
            raise _denied("forbidden character", path)
        if comp[-1] in " .":
            raise _denied("trailing dot or space", path)
        if is_reserved_name(comp):
            raise _denied("reserved device name", path)
        parts.append(comp)
    if not parts:
        raise DelegateError(ErrorCode.INVALID_INPUT, f"path refers to the workspace root: {_show(path)}")
    return "/".join(parts)


def _is_unc_or_device(p: str) -> bool:
    return p.replace("/", "\\").startswith("\\\\")


def is_within(root: str, path: str) -> bool:
    """True if canonical ``path`` equals or lies under canonical ``root`` (case-normalised)."""
    r, p = os.path.normcase(root), os.path.normcase(path)
    try:
        return os.path.commonpath([r, p]) == r
    except ValueError:  # different drives / mix of absolute and relative
        return False


def is_link_like(st: os.stat_result, path: str) -> bool:
    """Symlink, junction or any other reparse point."""
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    if getattr(st, "st_reparse_tag", 0):
        return True
    return os.path.isjunction(path)


@dataclass(frozen=True)
class FileIdentity:
    dev: int
    ino: int
    size: int

    @classmethod
    def of(cls, st: os.stat_result) -> FileIdentity:
        return cls(st.st_dev, st.st_ino, st.st_size)


@dataclass(frozen=True)
class Workspace:
    spec: WorkspaceSpec
    #: Canonical absolute root. Never returned to clients.
    root: str

    @property
    def id(self) -> str:
        return self.spec.id


@dataclass(frozen=True)
class ResolvedPath:
    #: Normalised requested path (used for display, evidence and hashes).
    rel: str
    #: Path of the real file relative to the root, ``/``-separated (long names, on-disk case).
    canonical_rel: str
    #: Absolute path that will be opened.
    open_path: str
    identity: FileIdentity
    #: True if a symlink/junction was traversed (only possible with ``follow_symlinks``).
    via_link: bool


class WorkspaceRegistry:
    """Canonicalised workspace roots. Misconfiguration raises INVALID_INPUT.

    Identical roots are refused. A root may sit strictly inside another only when the *outer*
    workspace is local-only (``allow_remote`` false): requests address a workspace by id, so a
    remote-approved inner tree is reachable remotely only through its own id, while a local-only
    inner tree can never be sent out through a remote-approved outer one.
    """

    def __init__(self, specs: Iterable[WorkspaceSpec]) -> None:
        self._by_id: dict[str, Workspace] = {}
        for spec in specs:
            if spec.id in self._by_id:
                raise DelegateError(ErrorCode.INVALID_INPUT, f"duplicate workspace id {spec.id!r}")
            self._by_id[spec.id] = Workspace(spec, self._canonical_root(spec))
        items = list(self._by_id.values())
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                if os.path.normcase(a.root) == os.path.normcase(b.root):
                    raise DelegateError(ErrorCode.INVALID_INPUT, f"workspaces {a.id!r} and {b.id!r} have the same root")
                outer = a if is_within(a.root, b.root) else b if is_within(b.root, a.root) else None
                if outer is not None and outer.spec.allow_remote:
                    raise DelegateError(
                        ErrorCode.INVALID_INPUT,
                        f"workspaces {a.id!r} and {b.id!r} are nested and the outer one ({outer.id!r}) has "
                        "allow_remote; only a local-only workspace may contain another",
                    )

    @staticmethod
    def _canonical_root(spec: WorkspaceSpec) -> str:
        raw = spec.root

        def bad(why: str) -> DelegateError:
            return DelegateError(ErrorCode.INVALID_INPUT, f"workspace {spec.id!r}: {why}")

        if not raw or "\x00" in raw:
            raise bad("empty or invalid root")
        if _is_unc_or_device(raw):
            raise bad("UNC or device roots are not supported")
        if not os.path.isabs(raw) or (os.name == "nt" and not os.path.splitdrive(raw)[0]):
            raise bad("root must be an absolute path")
        try:
            real = os.path.realpath(raw, strict=True)
        except OSError:
            raise bad("root does not exist") from None
        if _is_unc_or_device(real):
            raise bad("root resolves to a UNC or device path")
        if not os.path.isdir(real):
            raise bad("root is not a directory")
        return real

    def get(self, workspace_id: str) -> Workspace:
        ws = self._by_id.get(workspace_id)
        if ws is None:
            raise DelegateError(ErrorCode.ACCESS_DENIED, "unknown workspace")
        return ws

    def __contains__(self, workspace_id: object) -> bool:
        return workspace_id in self._by_id

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_id))


def resolve_path(ws: Workspace, rel: str) -> ResolvedPath | None:
    """Resolve an already-normalised relative path. Returns ``None`` if it does not exist.

    Walks every component with ``lstat``; a symlink/junction/reparse point is ACCESS_DENIED unless
    the workspace sets ``follow_symlinks``. In every case the final ``realpath`` must stay inside
    the root. Directories raise INVALID_INPUT; non-regular files raise ACCESS_DENIED.
    """
    parts = rel.split("/")
    cur = ws.root
    via_link = False
    st: os.stat_result | None = None
    for i, comp in enumerate(parts):
        cur = os.path.join(cur, comp)
        try:
            st = os.lstat(cur)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError:
            raise _denied("cannot inspect", rel) from None
        if is_link_like(st, cur):
            if not ws.spec.follow_symlinks:
                raise _denied("symlink or junction", rel)
            via_link = True
        elif i < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
            return None
    try:
        real = os.path.realpath(cur, strict=True)
    except OSError:
        return None  # dangling link
    if not is_within(ws.root, real) or os.path.normcase(real) == os.path.normcase(ws.root):
        raise _denied("escapes workspace root", rel)
    if via_link:
        try:
            st = os.stat(real)
        except OSError:
            return None
    assert st is not None
    if stat.S_ISDIR(st.st_mode):
        raise DelegateError(ErrorCode.INVALID_INPUT, f"directories are not supported, request files: {_show(rel)}")
    if not stat.S_ISREG(st.st_mode):
        raise _denied("not a regular file", rel)
    canonical_rel = os.path.relpath(real, ws.root).replace(os.sep, "/")
    return ResolvedPath(
        rel=rel,
        canonical_rel=canonical_rel,
        open_path=real if via_link else cur,
        identity=FileIdentity.of(st),
        via_link=via_link,
    )
