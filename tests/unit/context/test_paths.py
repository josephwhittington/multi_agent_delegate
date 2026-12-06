from __future__ import annotations

import os
from pathlib import Path

import pytest

from multi_agent_delegate.context import (
    WorkspaceContextBuilder,
    WorkspaceRegistry,
    is_reserved_name,
    normalize_relative_path,
)
from multi_agent_delegate.context.paths import is_within, resolve_path
from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, WorkspaceSpec

from .helpers import write


def _code(fn, *a):  # type: ignore[no-untyped-def]
    with pytest.raises(DelegateError) as ei:
        fn(*a)
    return ei.value.code


# ---------------------------------------------------------------- normalisation


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("a.py", "a.py"),
        ("src/app.py", "src/app.py"),
        ("src\\app.py", "src/app.py"),
        ("./src//app.py", "src/app.py"),
        ("src/./app.py", "src/app.py"),
        ("a b/c d.txt", "a b/c d.txt"),
        (".gitignore", ".gitignore"),
        ("con_fig.py", "con_fig.py"),
        ("CONSOLE.txt", "CONSOLE.txt"),
        ("über/файл.py", "über/файл.py"),
    ],
)
def test_normalize_accepts(raw: str, norm: str) -> None:
    assert normalize_relative_path(raw) == norm


@pytest.mark.parametrize(
    "raw",
    [
        "../x",
        "a/../../x",
        "a/..",
        "..\\x",
        "a\\..\\..\\x",
        "/etc/passwd",
        "\\Windows\\win.ini",
        "C:\\Windows\\win.ini",
        "C:x",
        "c:/x",
        "\\\\server\\share\\x",
        "//server/share/x",
        "\\\\?\\C:\\x",
        "\\\\.\\PhysicalDrive0",
        "//?/C:/x",
        "//./COM1",
        "a\x00b",
        "file.txt:stream",
        "file.txt::$DATA",
        "dir:ads/x",
        "a/b<c",
        "a|b",
        'a"b',
        "a?b",
        "a*b",
        "a\tb",
        "a\x1fb",
        "a.",
        "a ",
        "dir./x",
        "dir /x",
        "...",
        "x" * 1025,
    ],
)
def test_normalize_denies(raw: str) -> None:
    assert _code(normalize_relative_path, raw) is ErrorCode.ACCESS_DENIED


@pytest.mark.parametrize(
    "name",
    [
        *("CON", "con", "PRN", "AUX", "NUL", "nul.txt", "Nul.tar.gz", "COM1", "com9.log", "LPT1", "lpt9.txt"),
        *("COM1 .x", "COM\u00b9", "CONIN$", "conout$"),
    ],
)
def test_reserved_names(name: str) -> None:
    assert is_reserved_name(name)
    assert _code(normalize_relative_path, f"dir/{name}") is ErrorCode.ACCESS_DENIED


@pytest.mark.parametrize("raw", ["", ".", "./", "./.", ".\\\\"])
def test_normalize_root_is_invalid_input(raw: str) -> None:
    assert _code(normalize_relative_path, raw) is ErrorCode.INVALID_INPUT


def test_is_within() -> None:
    root = os.path.realpath(".")
    assert is_within(root, root)
    assert is_within(root, os.path.join(root, "x"))
    assert not is_within(os.path.join(root, "x"), root)
    assert not is_within(root, root + "x")  # sibling with common string prefix


@pytest.mark.skipif(os.name != "nt", reason="drive letters are Windows-only")
def test_is_within_other_drive() -> None:
    assert not is_within("C:\\a", "D:\\a")


# ---------------------------------------------------------------- registry


def _spec(id: str, root: str | Path) -> WorkspaceSpec:
    return WorkspaceSpec(id=id, root=str(root))


def test_registry_canonicalises(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    reg = WorkspaceRegistry([_spec("a", tmp_path / "a" / "." / "")])
    assert reg.get("a").root == os.path.realpath(tmp_path / "a")
    assert "a" in reg
    assert reg.ids == ("a",)


def test_registry_unknown_workspace_access_denied(tmp_path: Path) -> None:
    reg = WorkspaceRegistry([_spec("a", tmp_path)])
    assert _code(reg.get, "nope") is ErrorCode.ACCESS_DENIED


def test_registry_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _code(WorkspaceRegistry, [_spec("x", tmp_path / "a"), _spec("x", tmp_path / "b")]) is ErrorCode.INVALID_INPUT


def _rspec(id: str, root: str | Path, allow_remote: bool) -> WorkspaceSpec:
    return WorkspaceSpec(id=id, root=str(root), allow_remote=allow_remote)


@pytest.mark.parametrize("child", ["inner", "inner/deeper"])
@pytest.mark.parametrize("inner_remote", [False, True])
def test_registry_nested_under_local_outer_ok(tmp_path: Path, child: str, inner_remote: bool) -> None:
    (tmp_path / child).mkdir(parents=True)
    p, c = _rspec("p", tmp_path, False), _rspec("c", tmp_path / child, inner_remote)
    for order in ([p, c], [c, p]):
        reg = WorkspaceRegistry(order)
        assert reg.ids == ("c", "p")
        assert reg.get("c").root == os.path.realpath(tmp_path / child)
        assert reg.get("p").root == os.path.realpath(tmp_path)


@pytest.mark.parametrize("child", ["inner", "inner/deeper"])
@pytest.mark.parametrize("inner_remote", [False, True])
def test_registry_nested_under_remote_outer_refused(tmp_path: Path, child: str, inner_remote: bool) -> None:
    """A local-only tree must never be reachable through a remote-approved outer workspace."""
    (tmp_path / child).mkdir(parents=True)
    p, c = _rspec("p", tmp_path, True), _rspec("c", tmp_path / child, inner_remote)
    for order in ([p, c], [c, p]):
        with pytest.raises(DelegateError) as ei:
            WorkspaceRegistry(order)
        assert ei.value.code is ErrorCode.INVALID_INPUT
        assert "'p'" in str(ei.value)
        assert "allow_remote" in str(ei.value)


def test_registry_nested_inner_path_resolves_in_both(tmp_path: Path) -> None:
    (tmp_path / "inner").mkdir()
    (tmp_path / "inner" / "f.py").write_text("x = 1\n", encoding="utf-8")
    reg = WorkspaceRegistry([_rspec("p", tmp_path, False), _rspec("c", tmp_path / "inner", True)])
    via_outer = resolve_path(reg.get("p"), "inner/f.py")
    via_inner = resolve_path(reg.get("c"), "f.py")
    assert via_outer is not None
    assert via_inner is not None
    assert os.path.normcase(via_outer.open_path) == os.path.normcase(via_inner.open_path)
    # The inner workspace cannot reach back up into the outer tree.
    assert _code(normalize_relative_path, "../inner/f.py") is ErrorCode.ACCESS_DENIED


def test_registry_same_root_twice(tmp_path: Path) -> None:
    assert _code(WorkspaceRegistry, [_spec("a", tmp_path), _spec("b", tmp_path / ".")]) is ErrorCode.INVALID_INPUT


def test_registry_sibling_roots_with_common_prefix_ok(tmp_path: Path) -> None:
    (tmp_path / "proj").mkdir()
    (tmp_path / "project").mkdir()
    reg = WorkspaceRegistry([_spec("a", tmp_path / "proj"), _spec("b", tmp_path / "project")])
    assert reg.ids == ("a", "b")


@pytest.mark.parametrize(
    "root",
    ["\\\\server\\share", "//server/share", "\\\\?\\C:\\Windows", "\\\\.\\C:\\", "//?/C:/x", "relative/dir", ""],
)
def test_registry_rejects_bad_roots(root: str) -> None:
    assert _code(WorkspaceRegistry, [_spec("a", root)]) is ErrorCode.INVALID_INPUT


@pytest.mark.skipif(os.name != "nt", reason="rooted-without-drive paths are a Windows concept")
def test_registry_rejects_driveless_root() -> None:
    assert _code(WorkspaceRegistry, [_spec("a", "\\Windows")]) is ErrorCode.INVALID_INPUT


def test_registry_rejects_missing_and_file_roots(tmp_path: Path) -> None:
    assert _code(WorkspaceRegistry, [_spec("a", tmp_path / "missing")]) is ErrorCode.INVALID_INPUT
    f = write(tmp_path, "f.txt", "x")
    assert _code(WorkspaceRegistry, [_spec("a", f)]) is ErrorCode.INVALID_INPUT
    assert _code(WorkspaceRegistry, [_spec("a", "C:\\x\x00y")]) is ErrorCode.INVALID_INPUT


def test_builder_constructor_validates_roots(tmp_path: Path) -> None:
    cfg = AppConfig(workspaces=(_spec("a", tmp_path / "missing"),))
    with pytest.raises(DelegateError) as ei:
        WorkspaceContextBuilder(cfg)
    assert ei.value.code is ErrorCode.INVALID_INPUT
    assert str(tmp_path) not in ei.value.safe_message  # no absolute host path in messages


# ---------------------------------------------------------------- resolution


def test_resolve_regular_file_and_missing(tmp_path: Path) -> None:
    write(tmp_path, "src/a.py", "x = 1\n")
    write(tmp_path, "file.txt", "x")
    ws = WorkspaceRegistry([_spec("a", tmp_path)]).get("a")
    r = resolve_path(ws, "src/a.py")
    assert r is not None
    assert r.canonical_rel == "src/a.py"
    assert r.identity.size == len("x = 1\n")
    assert not r.via_link
    assert resolve_path(ws, "src/nope.py") is None
    assert resolve_path(ws, "nope/a.py") is None
    assert resolve_path(ws, "file.txt/child") is None  # file used as a directory


def test_resolve_directory_is_invalid_input(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    ws = WorkspaceRegistry([_spec("a", tmp_path)]).get("a")
    assert _code(resolve_path, ws, "src") is ErrorCode.INVALID_INPUT


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive filesystem assumed")
def test_resolve_canonical_case(tmp_path: Path) -> None:
    write(tmp_path, "Src/App.py", "x")
    ws = WorkspaceRegistry([_spec("a", tmp_path)]).get("a")
    r = resolve_path(ws, "src/app.py")
    assert r is not None
    assert r.rel == "src/app.py"
    assert r.canonical_rel == "Src/App.py"
