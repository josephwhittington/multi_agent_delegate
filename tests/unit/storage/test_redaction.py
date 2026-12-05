"""T11 defence in depth: string scrubbing before persistence."""

from __future__ import annotations

import pytest

from multi_agent_delegate.storage.redaction import (
    REDACTED_PREFIX,
    is_sensitive,
    scrub,
    scrub_error_code,
    scrub_opt,
)

SAFE = [
    "qwen2.5-coder:7b",
    "qwen3.5:4b-q4_K_M",
    "hf.co/bartowski/Qwen2.5-Coder-7B-GGUF:Q4_K_M",
    "library/qwen3:4b",
    "ollama",
    "job-0001",
    "batch:2026-12-05T10:00",
    "task.a_b-c",
]

UNSAFE = [
    r"C:\Users\alice\x.py",
    "C:/Users/alice",
    "d:\\data",
    r"\\server\share\f",
    r"\\?\C:\x",
    "//server/share",
    "/home/bob/project",
    "/Users/carol/x",
    "/etc/passwd",
    "~/secrets",
    r"%USERPROFILE%\x",
    "$HOME/x",
    "relative\\Users\\dave\\x",
    "AKIAIOSFODNN7EXAMPLE",
    "ghp_" + "a1" * 18,
    "github_pat_" + "x" * 30,
    "sk-" + "A" * 32,
    "sk-ant-api03-" + "b" * 30,
    "xoxb-1234567890-abc",
    "AIza" + "c" * 35,
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
    "-----BEGIN RSA PRIVATE KEY-----",
    "password=hunter2",
    "api_key: abc",
    "x" * 300,
    "line\nbreak",
    "nul\x00byte",
]


@pytest.mark.parametrize("value", SAFE)
def test_safe_values_pass_through(value: str) -> None:
    assert not is_sensitive(value)
    assert scrub(value) == value


@pytest.mark.parametrize("value", UNSAFE)
def test_T11_unsafe_values_are_redacted(value: str) -> None:
    out = scrub(value)
    assert out.startswith(REDACTED_PREFIX)
    assert len(out) == len(REDACTED_PREFIX) + 16
    assert value not in out


def test_redaction_is_deterministic_distinct_and_idempotent() -> None:
    a, b = scrub(r"C:\a"), scrub(r"C:\b")
    assert a == scrub(r"C:\a")
    assert a != b
    assert scrub(a) == a


def test_scrub_opt_and_error_codes() -> None:
    assert scrub_opt(None) is None
    assert scrub_opt("ok") == "ok"
    assert scrub_error_code(None) is None
    assert scrub_error_code("PROVIDER_ERROR") == "PROVIDER_ERROR"
    assert scrub_error_code("failed to read x").startswith(REDACTED_PREFIX)  # spaces: not a code
    assert scrub_error_code("AKIAIOSFODNN7EXAMPLE").startswith(REDACTED_PREFIX)
