"""Architecture guards: the §2 dependency rule and schema snapshots."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "multi_agent_delegate"

#: module -> multi_agent_delegate subpackages it may import (besides itself).
ALLOWED: dict[str, set[str]] = {
    "contracts": set(),
    "process": {"contracts"},
    "providers": {"contracts", "process"},
    "context": {"contracts"},
    "scheduling": {"contracts"},
    "validation": {"contracts", "process"},
    "storage": {"contracts"},
    "service": {"contracts", "providers", "context", "scheduling", "validation", "storage", "process"},
    "mcp_server": {"contracts", "service"},
    "cli": {"contracts", "service"},
}


def _imports(path: Path) -> set[str]:
    return _imports_src(path.read_text("utf-8"), path.relative_to(PKG.parent).with_suffix("").parts)


def _imports_src(source: str, pkg_parts: tuple[str, ...]) -> set[str]:
    """``pkg_parts`` is the dotted module path split, e.g. ('multi_agent_delegate', 'x', 'mod')."""
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("multi_agent_delegate."):
                    found.add(a.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = list(pkg_parts[:-1])  # same for modules and __init__.py
                base = package[: len(package) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod.startswith("multi_agent_delegate."):
                found.add(mod.split(".")[1])
    return found


@pytest.mark.parametrize("module", sorted(ALLOWED))
def test_dependency_rule(module: str) -> None:
    violations = []
    for f in (PKG / module).rglob("*.py"):
        bad = _imports(f) - ALLOWED[module] - {module}
        if bad:
            violations.append(f"{f.relative_to(ROOT)} imports {sorted(bad)}")
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    ("src", "parts", "expected"),
    [
        ("from ..service import x", ("multi_agent_delegate", "providers", "ollama"), {"service"}),
        ("from ...service.a import x", ("multi_agent_delegate", "providers", "sub", "m"), {"service"}),
        ("from . import x", ("multi_agent_delegate", "providers", "__init__"), {"providers"}),
        ("import multi_agent_delegate.storage.db", ("multi_agent_delegate", "context", "m"), {"storage"}),
        ("from multi_agent_delegate.contracts import X", ("multi_agent_delegate", "context", "m"), {"contracts"}),
    ],
)
def test_import_scanner_detects(src: str, parts: tuple[str, ...], expected: set[str]) -> None:
    assert _imports_src(src, parts) == expected


def test_every_owned_module_exists() -> None:
    assert {p.name for p in PKG.iterdir() if p.is_dir() and not p.name.startswith("__")} == set(ALLOWED)


def test_schema_snapshots_are_current() -> None:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_schemas.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr + "\nrun: uv run python scripts/gen_schemas.py"
