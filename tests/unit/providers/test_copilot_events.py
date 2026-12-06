"""Offline unit tests for Copilot CLI event/usage parsing and failure classification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import DelegateError, ErrorCode, TokenCountSource
from multi_agent_delegate.providers.copilot_events import (
    CopilotRunOutcome,
    classify_failure,
    parse_events,
    parse_usage_file,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "copilot"


def _read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_parse_events_success_with_model_and_session() -> None:
    out = parse_events(_read_fixture("synthetic_success.jsonl"))
    assert out.terminal is True
    assert out.success is True
    assert out.model == "gpt-5.4"
    assert out.session_id == "sess-123"
    assert out.final_text == "Fixed the bug."
    assert out.event_count == 3
    assert out.unknown_events == 0
    assert out.usage.input_tokens == 100
    assert out.usage.output_tokens == 40
    assert out.usage.cached_tokens == 25
    assert out.usage.thinking_tokens == 10
    assert out.usage.total_tokens == 140
    assert out.usage.token_count_source is TokenCountSource.PROVIDER


def test_parse_events_unknown_blank_and_cumulative_vs_delta() -> None:
    raw = "\n\n" + _read_fixture("synthetic_unknown_and_deltas.jsonl") + "\n"
    out = parse_events(raw)
    assert out.terminal is True
    assert out.success is True
    assert out.model == "claude-sonnet-4.6"
    assert out.session_id == "sess-456"
    assert out.event_count == 5
    assert out.unknown_events == 1
    assert out.usage.input_tokens == 200
    assert out.usage.output_tokens == 60
    assert out.usage.total_tokens == 260


def test_parse_events_delta_only_when_no_cumulative_total() -> None:
    stream = (
        '{"type": "usage.delta", "data": {"inputTokens": 10, "outputTokens": 4}}\n'
        '{"type": "usage.delta", "data": {"inputTokens": 15, "outputTokens": 6}}\n'
    )
    out = parse_events(stream)
    assert out.terminal is False
    assert out.usage.input_tokens == 25
    assert out.usage.output_tokens == 10
    assert out.usage.token_count_source is TokenCountSource.PROVIDER


def test_parse_events_truncated_last_line_is_non_terminal() -> None:
    out = parse_events(_read_fixture("synthetic_truncated.jsonl"))
    assert out.terminal is False
    assert out.final_text == "Partial answer"
    assert out.session_id == "sess-trunc"
    assert out.event_count == 2


@pytest.mark.parametrize(
    "payload",
    [
        None,
        '{"type": "result", "data": {"success": "yes"}}\n',
        '{"type": "result", "data": {"ok": "yes"}}\n',
        '{"type": "result", "data": {"status": 123}}\n',
        '{"type": "result", "data": {"usage": "bad"}}\n',
    ],
)
def test_parse_events_malformed_terminal_raises(payload: str | None) -> None:
    text = _read_fixture("synthetic_malformed_terminal.jsonl") if payload is None else payload
    with pytest.raises(DelegateError) as exc:
        parse_events(text)
    assert exc.value.code is ErrorCode.BAD_OUTPUT


def test_parse_events_empty_and_denied_tool() -> None:
    empty = parse_events("")
    assert empty.terminal is False
    assert empty.final_text is None
    assert empty.event_count == 0
    assert empty.usage.token_count_source is TokenCountSource.UNAVAILABLE

    denied = parse_events(_read_fixture("synthetic_denied_tool.jsonl"))
    assert denied.terminal is True
    assert denied.success is False
    assert denied.denied_tools == ("shell(git push)",)
    assert denied.final_text is None
    assert "Denied by policy" in denied.errors[0]


def test_parse_events_bounds_errors_and_scrubs_tokens() -> None:
    lines = [json.dumps({"type": "error", "data": {"message": "ghp_secret123 " + "x" * 600}}) for _ in range(15)]
    out = parse_events("\n".join(lines))
    assert len(out.errors) == 10
    assert all(len(e) <= 500 for e in out.errors)
    assert all("ghp_" not in e for e in out.errors)


def test_parse_usage_file_credits_and_model_metrics_not_double_counted() -> None:
    usage = parse_usage_file(_read_fixture("synthetic_usage.json"))
    assert usage.ai_credits == pytest.approx(1.2345)
    assert usage.ai_credits_source == "provider"
    assert usage.input_tokens == 1500
    assert usage.output_tokens == 300
    assert usage.cached_tokens == 300
    assert usage.thinking_tokens == 50
    assert usage.total_tokens == 1200
    assert usage.token_count_source is TokenCountSource.PROVIDER


def test_parse_usage_file_missing_fields_stay_none() -> None:
    usage = parse_usage_file(_read_fixture("synthetic_usage_minimal.json"))
    assert usage.input_tokens == 42
    assert usage.output_tokens is None
    assert usage.cached_tokens is None
    assert usage.thinking_tokens is None
    assert usage.total_tokens is None
    assert usage.ai_credits is None
    assert usage.ai_credits_source is None
    assert usage.token_count_source is TokenCountSource.PROVIDER

    empty_usage = parse_usage_file("{}")
    assert empty_usage.input_tokens is None
    assert empty_usage.token_count_source is TokenCountSource.UNAVAILABLE


@pytest.mark.parametrize("bad_text", ["{not json", "[]"])
def test_parse_usage_file_malformed_raises(bad_text: str) -> None:
    with pytest.raises(DelegateError) as exc:
        parse_usage_file(bad_text)
    assert exc.value.code is ErrorCode.BAD_OUTPUT


@pytest.mark.parametrize(
    ("stderr", "exit_code", "terminal", "success", "final_text", "denied_tools", "expected"),
    [
        ("Please run copilot login (not logged in)", 1, False, None, None, (), ErrorCode.AUTH_REQUIRED),
        ("Plan: additional usage required; quota reached", 1, True, False, None, (), ErrorCode.QUOTA_EXHAUSTED),
        ("HTTP 429 Too Many Requests - rate limit", 1, True, False, None, (), ErrorCode.RATE_LIMITED),
        ("", 1, True, False, None, ("shell(rm)",), ErrorCode.APPROVAL_REQUIRED),
        ("", 0, False, None, "partial text", (), ErrorCode.PARTIAL_RESULT),
        ("", 0, False, None, None, (), ErrorCode.BAD_OUTPUT),
        ("unexpected crash", 2, True, False, None, (), ErrorCode.PROCESS_FAILED),
        ("", 0, True, True, None, (), ErrorCode.BAD_OUTPUT),
    ],
)
def test_classify_failure_branches(
    stderr: str,
    exit_code: int | None,
    terminal: bool,
    success: bool | None,
    final_text: str | None,
    denied_tools: tuple[str, ...],
    expected: ErrorCode,
) -> None:
    outcome = CopilotRunOutcome(
        final_text=final_text,
        model=None,
        session_id=None,
        terminal=terminal,
        success=success,
        denied_tools=denied_tools,
        errors=(),
        event_count=1 if terminal else 0,
        unknown_events=0,
        usage=parse_usage_file("{}"),
    )
    err = classify_failure("copilot", outcome, stderr, exit_code)
    assert err.code is expected


def test_classify_failure_never_echoes_tokens_or_long_stderr() -> None:
    outcome = parse_events("")
    long_stderr = "gho_secret999 github_pat_abc123 " + ("z" * 1000)
    err = classify_failure("copilot", outcome, long_stderr, 1)
    assert len(err.safe_message) <= 500
    for prefix in ("ghp_", "gho_", "github_pat_"):
        assert prefix not in err.safe_message


def test_live_t19_capture_parses() -> None:
    """Real Copilot CLI 1.0.121 output captured at live gate T19 (claude-haiku-5.5, 'READY')."""
    out = parse_events(_read_fixture("live_t19_stdout.jsonl"))
    assert out.terminal is True
    assert out.success is True
    assert out.final_text == "READY"
    assert out.model == "claude-haiku-5.5"
    assert out.session_id
    assert out.errors == ()
    assert out.denied_tools == ()

    usage = parse_usage_file(_read_fixture("live_t19_usage.json"))
    assert usage.ai_credits == pytest.approx(0.32194)
    assert usage.ai_credits_source == "provider"
    assert usage.input_tokens == 25740
    assert usage.output_tokens == 4
    assert usage.cached_tokens == 0
    assert usage.thinking_tokens == 0
    assert usage.token_count_source == TokenCountSource.PROVIDER


def test_result_event_exit_code_sets_success() -> None:
    ok = parse_events('{"type": "result", "sessionId": "s", "exitCode": 0}\n')
    bad = parse_events('{"type": "result", "sessionId": "s", "exitCode": 2}\n')
    assert ok.success is True
    assert bad.success is False
    with pytest.raises(DelegateError) as ei:
        parse_events('{"type": "result", "exitCode": "0"}\n')
    assert ei.value.code == ErrorCode.BAD_OUTPUT
