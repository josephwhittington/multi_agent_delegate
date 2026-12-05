"""Credential redaction for text that leaves the process (log analysis output, metrics, errors).

``redact(text) -> (redacted_text, count)``. Patterns are applied in a fixed order, most specific
first; a value that is already ``[REDACTED:...]`` is never counted twice. Redaction is best-effort
defence in depth: secret *files* are never read in the first place (see ``patterns``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_R = "[REDACTED:{}]"


@dataclass(frozen=True)
class _Rule:
    name: str
    regex: re.Pattern[str]
    #: Replacement builder; default replaces the whole match.
    repl: Callable[[re.Match[str]], str] | None = None


def _keep_prefix(name: str, group: int = 1) -> Callable[[re.Match[str]], str]:
    """Keep the first ``group`` groups (e.g. ``password=``) and redact the rest."""

    def f(m: re.Match[str]) -> str:
        return "".join(m.group(i) or "" for i in range(1, group + 1)) + _R.format(name)

    return f


_NOT_REDACTED = r"(?!\[REDACTED:)"

_RULES: tuple[_Rule, ...] = (
    _Rule(
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
            r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|[\s\S]*\Z)"
        ),
    ),
    _Rule("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")),
    _Rule(
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA|AGPA|AIDA|AIPA|ANPA|ANVA|AROA|APKA)[A-Z0-9]{16}\b"),
    ),
    _Rule("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b")),
    _Rule(
        "gitlab_token",
        re.compile(r"\bgl(?:pat|ptt|dt|rt|oas|cbt|imt|ft|soat|agent|feed)-[A-Za-z0-9_-]{20,}"),
    ),
    _Rule("slack_token", re.compile(r"\bxox[abposre]-[A-Za-z0-9-]{10,}")),
    _Rule(
        "slack_webhook",
        re.compile(r"https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9_/-]+"),
    ),
    _Rule(
        "connection_string_password",
        re.compile(r"(\b[A-Za-z][A-Za-z0-9+.-]*://[^\s:/@]*:)" + _NOT_REDACTED + r"([^\s@/]+)(?=@)"),
        _keep_prefix("password"),
    ),
    _Rule(
        "bearer_token",
        # Requires a digit so prose such as "token authentication" is left alone.
        re.compile(
            r"(?i)(\b(?:bearer|token|basic)\s+)"
            + _NOT_REDACTED
            + r"(?=[A-Za-z0-9\-._~+/]*\d)([A-Za-z0-9\-._~+/]{12,}=*)"
        ),
        _keep_prefix("bearer_token"),
    ),
    _Rule(
        "assignment",
        re.compile(
            r"(?i)(\b[A-Za-z0-9_.-]*"
            r"(?:password|passwd|pwd|secret|api[_-]?key|apikey|access[_-]?key|auth[_-]?token|access[_-]?token"
            r"|refresh[_-]?token|client[_-]?secret|private[_-]?key|token)"
            r"[A-Za-z0-9_.-]*[\"']?\s*[:=]\s*)" + _NOT_REDACTED + r"(\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;&\"']+)"
        ),
        _keep_prefix("secret"),
    ),
)

REDACTION_RULES: tuple[str, ...] = tuple(r.name for r in _RULES)


def redact(text: str) -> tuple[str, int]:
    """Return ``(text with credentials replaced by [REDACTED:<kind>], number of replacements)``."""
    total = 0
    for rule in _RULES:
        if rule.repl is not None:
            text, n = rule.regex.subn(rule.repl, text)
        else:
            text, n = rule.regex.subn(_R.format(rule.name).replace("\\", "\\\\"), text)
        total += n
    return text, total
