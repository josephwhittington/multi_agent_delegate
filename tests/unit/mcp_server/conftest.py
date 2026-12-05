"""W6 private fixtures: isolate config discovery from the developer's real environment."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "user home"
    for var in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.setenv(var, str(home / var.lower()))
    for var in ("MULTI_AGENT_DELEGATE_CONFIG", "MULTI_AGENT_DELEGATE_FAKE_SERVICE", "MULTI_AGENT_DELEGATE_LOG_LEVEL"):
        monkeypatch.delenv(var, raising=False)
    return home
