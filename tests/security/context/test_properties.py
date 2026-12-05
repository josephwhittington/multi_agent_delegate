"""Hypothesis properties: hostile path strings never resolve outside the root; budget invariant."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from multi_agent_delegate.context import (
    WorkspaceContextBuilder,
    WorkspaceRegistry,
    normalize_relative_path,
    resolve_path,
)
from multi_agent_delegate.context.paths import is_within
from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode, WorkspaceSpec

from ...unit.context.helpers import req, write

MARKER = "OUTSIDE-ROOT-MARKER"

TOKENS = [
    ".", "..", "/", "\\", ":", "a", "a.txt", "sub", "jx", "sl", "outside", "loot.txt", "~", " ", "\x00",
    "C:", "c:", "\\\\", "//", "?", "*", "con", "NUL", "$DATA", "::", "%2e", chr(0x2024), chr(0xFF0E), "\t", "..."
]  # fmt: skip

paths = st.one_of(
    st.lists(st.sampled_from(TOKENS), min_size=1, max_size=12).map("".join),
    st.text(min_size=1, max_size=40),
)


@pytest.fixture(scope="module")
def layout(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path, bool]]:
    base = tmp_path_factory.mktemp("prop")
    root, outside = base / "root", base / "outside"
    root.mkdir()
    outside.mkdir()
    write(outside, "loot.txt", MARKER + "\n")
    write(root, "a.txt", "inside\n")
    write(root, "sub/a.txt", "inside\n")
    links = False
    try:
        os.symlink(outside, root / "sl", target_is_directory=True)
        links = True
    except OSError:
        pass
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "jx"), str(outside)], capture_output=True)
        links = links or r.returncode == 0
    yield root, outside, links
    shutil.rmtree(base, ignore_errors=True)


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(raw=paths, follow=st.booleans())
def test_pathological_paths_never_resolve_outside_root(layout: tuple[Path, Path, bool], raw: str, follow: bool) -> None:
    root, _outside, _ = layout
    ws = WorkspaceRegistry([WorkspaceSpec(id="ws", root=str(root), follow_symlinks=follow)]).get("ws")
    err: DelegateError | None = None
    try:
        rel = normalize_relative_path(raw)
        resolved = resolve_path(ws, rel)
    except DelegateError as e:
        err = e
    if err is not None:
        assert err.code in (ErrorCode.ACCESS_DENIED, ErrorCode.INVALID_INPUT)
        assert str(root) not in err.safe_message
        return
    if resolved is not None:
        assert is_within(ws.root, os.path.realpath(resolved.open_path))
        assert ".." not in rel.split("/")


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(raw=st.lists(paths, min_size=1, max_size=4), follow=st.booleans())
def test_build_never_returns_outside_content(layout: tuple[Path, Path, bool], raw: list[str], follow: bool) -> None:
    root, _outside, _ = layout
    b = WorkspaceContextBuilder(AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(root), follow_symlinks=follow),)))
    try:
        bundle = b.build_sync(req(*raw, validate=False), 100_000)
    except DelegateError:
        return
    assert MARKER not in bundle.content


def test_layout_has_links(layout: tuple[Path, Path, bool]) -> None:
    if not layout[2]:
        pytest.skip("neither symlinks nor junctions could be created; escape properties ran without links")


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    files=st.lists(st.text(max_size=400), min_size=1, max_size=6),
    budget=st.integers(min_value=0, max_value=600),
    max_file=st.integers(min_value=1, max_value=500),
)
def test_budget_invariant(
    tmp_path_factory: pytest.TempPathFactory, files: list[str], budget: int, max_file: int
) -> None:
    root = tmp_path_factory.mktemp("budget")
    names = []
    for i, text in enumerate(files):
        write(root, f"f{i}.txt", text)
        names.append(f"f{i}.txt")
    cfg = AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(root), max_file_bytes=max_file),))
    b = WorkspaceContextBuilder(cfg)
    try:
        bundle = b.build_sync(req(*names), budget)
    except DelegateError as e:
        code = e.code
        assert code is ErrorCode.CONTEXT_OVERFLOW
        return
    assert bundle.estimated_tokens <= budget
    assert bundle.estimated_tokens == b.estimator.estimate(bundle.content)
    # every requested file is accounted for: included or omitted (never silently dropped)
    accounted = set(bundle.file_hashes) | {o.path for o in bundle.omitted_items}
    assert accounted == set(names)
    for ev in bundle.evidence:
        assert ev.content_sha256 == bundle.file_hashes[ev.path]
