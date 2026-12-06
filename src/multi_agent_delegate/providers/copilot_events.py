"""Parser and failure classifier for GitHub Copilot CLI (1.0.121) headless output."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from multi_agent_delegate.contracts import DelegateError, ErrorCode, TokenCountSource, Usage

__all__ = [
    "CopilotRunOutcome",
    "classify_failure",
    "parse_events",
    "parse_usage_file",
]

# Checked against live 1.0.121 output at T19 (2026-12-05, fixture live_t19_*): terminal event
# ``result`` (top level: exitCode, sessionId, usage), final text in ``assistant.message`` data.content,
# model in assistant.message data.model. Other names below remain unverified fallbacks.
_EVENT_TYPE_KEY = "type"
_EVENT_DATA_KEY = "data"
_INIT_EVENT_TYPES = frozenset({"session.start", "session.init", "init"})
_ASSISTANT_EVENT_TYPES = frozenset({"assistant.message", "assistant_message", "message"})
_USAGE_EVENT_TYPES = frozenset({"session.usage", "usage", "usage.delta", "turn.usage"})
_CUMULATIVE_USAGE_EVENT_TYPES = frozenset({"session.usage", "usage"})
_TOOL_EVENT_TYPES = frozenset(
    {"tool.execution_start", "tool.execution_complete", "tool.denied", "permission.denied", "tool_result"}
)
_DENIED_EVENT_TYPES = frozenset({"tool.denied", "permission.denied"})
_ERROR_EVENT_TYPES = frozenset({"error", "session.error"})
_TERMINAL_EVENT_TYPES = frozenset({"result", "session.end", "turn.end", "done"})
_MODEL_KEYS = ("model", "model_id", "modelId")
_SESSION_ID_KEYS = ("sessionId", "session_id")
_TEXT_KEYS = ("final_text", "response", "text", "content", "output", "message")
_ERROR_KEYS = ("error", "message", "detail", "reason")
_TOOL_NAME_KEYS = ("toolName", "tool_name", "tool", "name")
_DENIED_LIST_KEYS = ("denied_tools", "deniedTools")
_USAGE_KEY = "usage"
_SUCCESS_STATUSES = frozenset({"success", "succeeded", "completed", "ok"})
_FAILURE_STATUSES = frozenset({"error", "failed", "failure", "cancelled", "canceled"})
_DENIED_STATUSES = frozenset({"denied", "rejected", "blocked"})
_USAGE_FILE_NANO_AIU_KEY = "totalNanoAiu"
_USAGE_FILE_MODEL_METRICS_KEY = "modelMetrics"
_INPUT_TOKEN_KEYS = ("inputTokens", "input_tokens")
_OUTPUT_TOKEN_KEYS = ("outputTokens", "output_tokens")
_CACHED_TOKEN_KEYS = ("cacheReadTokens", "cachedTokens", "cache_read_tokens", "cached_tokens")
_THINKING_TOKEN_KEYS = ("reasoningTokens", "thinkingTokens", "reasoning_tokens", "thinking_tokens")
_TOTAL_TOKEN_KEYS = ("totalTokens", "total_tokens")

_MAX_ERRORS = 10
_MAX_MSG_CHARS = 500

_TOKEN_RE = re.compile(r"(?:ghp|gho|github_pat)_[A-Za-z0-9_]*")
_AUTH_RE = re.compile(
    r"authenticat|not signed in|sign[- ]in required|unauthenticated|login required|not logged in|copilot login|"
    r"unauthorized|invalid token",
    re.I,
)
_QUOTA_RE = re.compile(r"quota|limit reached|usage limit|additional usage|plan: 100% used", re.I)
_RATE_RE = re.compile(r"\b429\b|rate[- ]limit|too many requests", re.I)


@dataclass(frozen=True)
class CopilotRunOutcome:
    """Normalised view of one headless Copilot CLI ``--output-format json`` stream."""

    final_text: str | None
    model: str | None
    session_id: str | None
    terminal: bool
    success: bool | None
    denied_tools: tuple[str, ...]
    errors: tuple[str, ...]
    event_count: int
    unknown_events: int
    usage: Usage


def _nonneg_int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _nonneg_float(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0:
        return float(v)
    return None


def _scrub(text: str, *, limit: int = _MAX_MSG_CHARS) -> str:
    return _TOKEN_RE.sub("[REDACTED]", text)[:limit]


def _first_str(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for k in keys:
        v = mapping.get(k)
        if isinstance(v, str) and v:
            return v
    return None


def _first_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for k in keys:
        n = _nonneg_int(mapping.get(k))
        if n is not None:
            return n
    return None


def _extract_usage(raw: Mapping[str, Any], *, nano_aiu: Any = None) -> Usage:
    inp = _first_int(raw, _INPUT_TOKEN_KEYS)
    outp = _first_int(raw, _OUTPUT_TOKEN_KEYS)
    cached = _first_int(raw, _CACHED_TOKEN_KEYS)
    thinking = _first_int(raw, _THINKING_TOKEN_KEYS)
    total = _first_int(raw, _TOTAL_TOKEN_KEYS)
    nano = _nonneg_float(nano_aiu if nano_aiu is not None else raw.get(_USAGE_FILE_NANO_AIU_KEY))
    ai_credits = nano / 1e9 if nano is not None else None
    known = any(v is not None for v in (inp, outp, cached, thinking, total))
    return Usage(
        input_tokens=inp,
        output_tokens=outp,
        cached_tokens=cached,
        thinking_tokens=thinking,
        total_tokens=total,
        token_count_source=TokenCountSource.PROVIDER if known else TokenCountSource.UNAVAILABLE,
        ai_credits=ai_credits,
        ai_credits_source="provider" if ai_credits is not None else None,
    )


def _add_usage_totals(totals: dict[str, int | None], raw: Mapping[str, Any]) -> None:
    for field, keys in (
        ("input_tokens", _INPUT_TOKEN_KEYS),
        ("output_tokens", _OUTPUT_TOKEN_KEYS),
        ("cached_tokens", _CACHED_TOKEN_KEYS),
        ("thinking_tokens", _THINKING_TOKEN_KEYS),
        ("total_tokens", _TOTAL_TOKEN_KEYS),
    ):
        val = _first_int(raw, keys)
        if val is not None:
            totals[field] = (totals[field] or 0) + val


def _usage_from_totals(totals: Mapping[str, int | None], *, nano_aiu: Any = None) -> Usage:
    nano = _nonneg_float(nano_aiu)
    ai_credits = nano / 1e9 if nano is not None else None
    known = any(
        totals.get(k) is not None
        for k in ("input_tokens", "output_tokens", "cached_tokens", "thinking_tokens", "total_tokens")
    )
    return Usage(
        input_tokens=totals.get("input_tokens"),
        output_tokens=totals.get("output_tokens"),
        cached_tokens=totals.get("cached_tokens"),
        thinking_tokens=totals.get("thinking_tokens"),
        total_tokens=totals.get("total_tokens"),
        token_count_source=TokenCountSource.PROVIDER if known else TokenCountSource.UNAVAILABLE,
        ai_credits=ai_credits,
        ai_credits_source="provider" if ai_credits is not None else None,
    )


def _append_error(errors: list[str], msg: str | None) -> None:
    if msg and len(errors) < _MAX_ERRORS:
        cleaned = _scrub(msg.strip())
        if cleaned:
            errors.append(cleaned)


def parse_events(stdout: str) -> CopilotRunOutcome:
    """Parse ``copilot --output-format json`` JSONL output."""
    final_text: str | None = None
    model: str | None = None
    session_id: str | None = None
    terminal = False
    success: bool | None = None
    denied_tools: list[str] = []
    errors: list[str] = []
    event_count = 0
    unknown_events = 0
    cumulative_usage: Usage | None = None
    delta_totals: dict[str, int | None] = {
        "input_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "thinking_tokens": None,
        "total_tokens": None,
    }

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        event_count += 1
        ev_type = ev.get(_EVENT_TYPE_KEY)
        if not isinstance(ev_type, str) or not ev_type:
            unknown_events += 1
            continue

        has_data = _EVENT_DATA_KEY in ev
        raw_data = ev.get(_EVENT_DATA_KEY)
        if ev_type in _TERMINAL_EVENT_TYPES:
            if has_data and raw_data is not None and not isinstance(raw_data, dict):
                raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: malformed terminal event data", retryable=False)
            payload: Mapping[str, Any] = raw_data if isinstance(raw_data, dict) else ev
            model = _first_str(payload, _MODEL_KEYS) or _first_str(ev, _MODEL_KEYS) or model
            session_id = _first_str(payload, _SESSION_ID_KEYS) or _first_str(ev, _SESSION_ID_KEYS) or session_id
            text = _first_str(payload, _TEXT_KEYS) or _first_str(ev, _TEXT_KEYS)
            if text and text.strip():
                final_text = text

            if "success" in payload and payload["success"] is not None:
                if not isinstance(payload["success"], bool):
                    raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: invalid terminal success flag", retryable=False)
                success = payload["success"]
            elif "ok" in payload and payload["ok"] is not None:
                if not isinstance(payload["ok"], bool):
                    raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: invalid terminal ok flag", retryable=False)
                success = payload["ok"]
            elif "status" in payload and payload["status"] is not None:
                if not isinstance(payload["status"], str):
                    raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: invalid terminal status", retryable=False)
                st = payload["status"].lower()
                success = True if st in _SUCCESS_STATUSES else (False if st in _FAILURE_STATUSES else None)
            elif "exitCode" in payload and payload["exitCode"] is not None:
                # Live 1.0.121 (T19): the top-level ``result`` event carries exitCode, sessionId, usage.
                if not isinstance(payload["exitCode"], int) or isinstance(payload["exitCode"], bool):
                    raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: invalid terminal exitCode", retryable=False)
                success = payload["exitCode"] == 0

            raw_usage = payload.get(_USAGE_KEY) if _USAGE_KEY in payload else ev.get(_USAGE_KEY)
            if raw_usage is not None and not isinstance(raw_usage, dict):
                raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: malformed terminal usage", retryable=False)
            if isinstance(raw_usage, dict):
                cumulative_usage = _extract_usage(
                    raw_usage, nano_aiu=payload.get(_USAGE_FILE_NANO_AIU_KEY) or ev.get(_USAGE_FILE_NANO_AIU_KEY)
                )

            for key in _DENIED_LIST_KEYS:
                dlist = payload.get(key)
                if isinstance(dlist, list):
                    for item in dlist:
                        if isinstance(item, str) and item:
                            denied_tools.append(item)
            if success is False:
                _append_error(errors, _first_str(payload, _ERROR_KEYS))
            elif isinstance(payload.get("error"), str):
                _append_error(errors, payload["error"])
            terminal = True
            continue

        payload = raw_data if isinstance(raw_data, dict) else ev
        model = _first_str(payload, _MODEL_KEYS) or _first_str(ev, _MODEL_KEYS) or model
        session_id = _first_str(payload, _SESSION_ID_KEYS) or _first_str(ev, _SESSION_ID_KEYS) or session_id

        if ev_type in _INIT_EVENT_TYPES:
            pass
        elif ev_type in _ASSISTANT_EVENT_TYPES:
            role = payload.get("role")
            if role is None or role == "assistant":
                text = _first_str(payload, _TEXT_KEYS)
                if text and text.strip():
                    final_text = text
            raw_usage = payload.get(_USAGE_KEY)
            if isinstance(raw_usage, dict):
                if payload.get("cumulative") is True or ev.get("cumulative") is True:
                    cumulative_usage = _extract_usage(raw_usage)
                else:
                    _add_usage_totals(delta_totals, raw_usage)
        elif ev_type in _USAGE_EVENT_TYPES:
            nested = payload.get(_USAGE_KEY)
            usage_map: Mapping[str, Any] = nested if isinstance(nested, dict) else payload
            if ev_type in _CUMULATIVE_USAGE_EVENT_TYPES or payload.get("cumulative") is True:
                cumulative_usage = _extract_usage(usage_map)
            else:
                _add_usage_totals(delta_totals, usage_map)
        elif ev_type in _TOOL_EVENT_TYPES:
            status_val = str(payload.get("status", "")).lower()
            is_denied = (
                payload.get("denied") is True or status_val in _DENIED_STATUSES or ev_type in _DENIED_EVENT_TYPES
            )
            if is_denied:
                denied_tools.append(_first_str(payload, _TOOL_NAME_KEYS) or "?")
                _append_error(errors, _first_str(payload, _ERROR_KEYS))
        elif ev_type in _ERROR_EVENT_TYPES:
            _append_error(errors, _first_str(payload, _ERROR_KEYS))
        else:
            unknown_events += 1

    usage = cumulative_usage if cumulative_usage is not None else _usage_from_totals(delta_totals)
    return CopilotRunOutcome(
        final_text=final_text,
        model=model,
        session_id=session_id,
        terminal=terminal,
        success=success,
        denied_tools=tuple(denied_tools),
        errors=tuple(errors),
        event_count=event_count,
        unknown_events=unknown_events,
        usage=usage,
    )


def parse_usage_file(text: str) -> Usage:
    """Parse JSON written by ``copilot --usage-output-file``."""
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: malformed usage file JSON", retryable=False) from exc
    if not isinstance(raw, dict):
        raise DelegateError(ErrorCode.BAD_OUTPUT, "copilot: usage file JSON must be an object", retryable=False)

    totals: dict[str, int | None] = {
        "input_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "thinking_tokens": None,
        "total_tokens": None,
    }
    model_metrics = raw.get(_USAGE_FILE_MODEL_METRICS_KEY)
    entries = (
        model_metrics.values()
        if isinstance(model_metrics, dict)
        else (model_metrics if isinstance(model_metrics, list) else ())
    )
    for entry in entries:
        if isinstance(entry, dict):
            # Live 1.0.121 (T19): token counts sit under modelMetrics[<model>].usage;
            # inputTokens already includes cacheRead/cacheWrite tokens.
            nested = entry.get("usage")
            _add_usage_totals(totals, nested if isinstance(nested, dict) else entry)

    return _usage_from_totals(totals, nano_aiu=raw.get(_USAGE_FILE_NANO_AIU_KEY))


def classify_failure(provider_id: str, outcome: CopilotRunOutcome, stderr: str, exit_code: int | None) -> DelegateError:
    """Map a failed Copilot CLI run to a normalised ``DelegateError``."""
    p = provider_id
    combined = "\n".join((*outcome.errors, stderr[-4000:]))
    if _AUTH_RE.search(combined):
        return DelegateError(ErrorCode.AUTH_REQUIRED, f"{p}: not signed in; run `copilot login`")
    if _QUOTA_RE.search(combined):
        if _RATE_RE.search(combined):
            return DelegateError(ErrorCode.RATE_LIMITED, f"{p}: rate limited by provider")
        return DelegateError(ErrorCode.QUOTA_EXHAUSTED, f"{p}: quota exhausted; work deferred")
    if _RATE_RE.search(combined):
        return DelegateError(ErrorCode.RATE_LIMITED, f"{p}: rate limited by provider")
    if outcome.denied_tools and not (outcome.final_text and outcome.final_text.strip()):
        return DelegateError(
            ErrorCode.APPROVAL_REQUIRED,
            f"{p}: tool action denied by policy with no final answer",
        )
    if not outcome.terminal:
        if outcome.final_text:
            return DelegateError(ErrorCode.PARTIAL_RESULT, f"{p}: stream ended without terminal event")
        return DelegateError(ErrorCode.BAD_OUTPUT, f"{p}: no terminal event (exit {exit_code})", retryable=False)
    if exit_code not in (0, None) or outcome.success is False:
        return DelegateError(ErrorCode.PROCESS_FAILED, f"{p}: process failed (exit {exit_code})")
    return DelegateError(ErrorCode.BAD_OUTPUT, f"{p}: empty response", retryable=False)
