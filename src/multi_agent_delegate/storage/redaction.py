"""Defence-in-depth scrubbing for every string the store persists (spec §7/§8, T11).

The contracts already keep prompts, file contents and absolute paths out of ``JobRecord`` and
``MetricSample``. This module guards the few free-form string fields that remain (ids, model ids,
provider ids, error codes) against a caller accidentally passing something sensitive.

Policy: a value that *looks* like an absolute host path, a home-directory path or a secret token is
never written. It is replaced by ``redacted:<16 hex>`` -- a truncated SHA-256 of the original, which
keeps distinct values distinct (job ids stay unique) without being reversible for high-entropy
inputs. Values that are merely too long or contain control characters are replaced the same way.
"""

from __future__ import annotations

import hashlib
import re

REDACTED_PREFIX = "redacted:"
MAX_FIELD_CHARS = 256

#: Absolute or home-relative host paths: ``C:\``, ``C:/``, UNC ``\\server``, ``//server``,
#: ``\\?\`` device paths, POSIX roots, ``~/``, and env-var home references.
_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]"),
    re.compile(r"\\\\"),
    re.compile(r"(?:^|[\s=:\"'(])//[^/\s]"),
    re.compile(r"(?:^|[\s=\"'(])/(?:home|Users|root|etc|var|tmp|mnt|opt|private|usr)(?:/|$)", re.IGNORECASE),
    re.compile(r"(?:^|[\s=\"'(])~[\\/]"),
    re.compile(r"%(?:USERPROFILE|HOMEPATH|APPDATA|LOCALAPPDATA|TEMP|TMP)%", re.IGNORECASE),
    re.compile(r"\$(?:HOME|USERPROFILE)\b"),
    re.compile(r"[\\/](?:Users|home|Documents and Settings)[\\/]", re.IGNORECASE),
)

#: Common credential shapes. Not exhaustive; anything matching is treated as a secret.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}"),  # AWS access key ids
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),  # GitHub tokens
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"),  # OpenAI / Anthropic style keys
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),  # Slack
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),  # Google API keys
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"),  # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(?:password|passwd|secret|token|api[_-]?key)\s*[=:]\s*\S+"),
)

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def looks_like_path(value: str) -> bool:
    return any(p.search(value) for p in _PATH_PATTERNS)


def looks_like_secret(value: str) -> bool:
    return any(p.search(value) for p in _SECRET_PATTERNS)


def is_sensitive(value: str) -> bool:
    """True if ``value`` must not be persisted verbatim."""
    return (
        len(value) > MAX_FIELD_CHARS
        or bool(_CONTROL_RE.search(value))
        or looks_like_path(value)
        or looks_like_secret(value)
    )


def _token(value: str) -> str:
    return REDACTED_PREFIX + hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def scrub(value: str) -> str:
    """Return ``value`` unchanged if safe, else a deterministic redaction token."""
    if value.startswith(REDACTED_PREFIX) and len(value) == len(REDACTED_PREFIX) + 16:
        return value
    return _token(value) if is_sensitive(value) else value


def scrub_opt(value: str | None) -> str | None:
    return None if value is None else scrub(value)


def scrub_error_code(value: str | None) -> str | None:
    """Error codes are short machine tokens (normally an ``ErrorCode`` value)."""
    if value is None:
        return None
    if _ERROR_CODE_RE.match(value) and not is_sensitive(value):
        return value
    return _token(value)
