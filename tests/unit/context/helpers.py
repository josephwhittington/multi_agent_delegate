"""Helpers shared by the context unit and security tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from multi_agent_delegate.contracts.models import TaskRequest, TaskType


def req(*paths: str, workspace_id: str = "ws", validate: bool = True) -> TaskRequest:
    """``validate=False`` bypasses the model's syntactic checks to deliver hostile input."""
    fields: dict[str, Any] = {
        "task_id": "t1",
        "task_type": TaskType.SUMMARIZE,
        "prompt": "summarize",
        "workspace_id": workspace_id,
        "relative_paths": tuple(paths),
    }
    return TaskRequest(**fields) if validate else TaskRequest.model_construct(**fields)


def write(root: Path, rel: str, data: str | bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        p.write_bytes(data.encode("utf-8"))
    else:
        p.write_bytes(data)
    return p


def make_symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"symlink creation not permitted on this host (enable Developer Mode): {e}")


def make_junction(link: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("NTFS junctions exist only on Windows")
    import subprocess

    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False)
    if r.returncode != 0 or not os.path.isjunction(link):
        pytest.skip(f"could not create junction: {r.stderr!r}")
