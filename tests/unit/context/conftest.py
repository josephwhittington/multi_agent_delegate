"""Fixtures private to the context tests (real temporary directories, no network)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from multi_agent_delegate.context import WorkspaceContextBuilder
from multi_agent_delegate.contracts import AppConfig, WorkspaceSpec

BuilderFactory = Callable[..., WorkspaceContextBuilder]


@pytest.fixture
def ws_root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def make_builder(ws_root: Path) -> BuilderFactory:
    def factory(estimator: Any = None, **spec: Any) -> WorkspaceContextBuilder:
        cfg = AppConfig(workspaces=(WorkspaceSpec(id="ws", root=str(ws_root), **spec),))
        return WorkspaceContextBuilder(cfg, estimator)

    return factory
