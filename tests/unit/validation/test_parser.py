"""T06: model text -> typed output, or BAD_OUTPUT (retryable). Never a false success."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.contracts import (
    DelegateError,
    ErrorCode,
    ExtractOutput,
    OutputParser,
    PatchOutput,
    ReviewOutput,
    SummaryOutput,
    TaskRequest,
    TaskType,
)
from multi_agent_delegate.validation.parser import (
    MAX_INPUT_CHARS,
    JsonOutputParser,
    extract_json_object,
    strip_reasoning,
)


def req(task_type: TaskType = TaskType.SUMMARIZE, **kw: Any) -> TaskRequest:
    return TaskRequest(task_id="t1", task_type=task_type, prompt="p", workspace_id="ws", **kw)


SUMMARY = {"kind": "summary", "summary": "adds numbers", "key_points": ["a"]}


@pytest.fixture
def parser() -> JsonOutputParser:
    return JsonOutputParser()


def bad(parser: JsonOutputParser, text: str, task_type: TaskType = TaskType.SUMMARIZE) -> DelegateError:
    with pytest.raises(DelegateError) as ei:
        parser.parse(req(task_type), text)
    assert ei.value.code is ErrorCode.BAD_OUTPUT
    assert ei.value.retryable is True
    return ei.value


def test_implements_protocol(parser: JsonOutputParser) -> None:
    assert isinstance(parser, OutputParser)


class TestT06Parse:
    def test_T06_plain_json(self, parser: JsonOutputParser) -> None:
        out = parser.parse(req(), json.dumps(SUMMARY))
        assert isinstance(out, SummaryOutput)
        assert out.summary == "adds numbers"

    def test_T06_fenced_json_block(self, parser: JsonOutputParser) -> None:
        text = f"Here you go:\n```json\n{json.dumps(SUMMARY)}\n```\nHope that helps."
        assert isinstance(parser.parse(req(), text), SummaryOutput)

    def test_T06_prefers_json_fence_over_other_fence(self, parser: JsonOutputParser) -> None:
        other = {"kind": "summary", "summary": "wrong"}
        text = f"```\n{json.dumps(other)}\n```\n```JSON\n{json.dumps(SUMMARY)}\n```"
        out = parser.parse(req(), text)
        assert isinstance(out, SummaryOutput)
        assert out.summary == "adds numbers"

    def test_T06_unlabelled_fence(self, parser: JsonOutputParser) -> None:
        text = f"```\n{json.dumps(SUMMARY)}\n```"
        assert isinstance(parser.parse(req(), text), SummaryOutput)

    def test_T06_balanced_object_in_prose(self, parser: JsonOutputParser) -> None:
        payload = {"kind": "summary", "summary": 'has } and { and "quotes" \\ inside'}
        text = f"Sure! {{not json}} The answer is {json.dumps(payload)} -- done."
        out = parser.parse(req(), text)
        assert isinstance(out, SummaryOutput)
        assert out.summary == payload["summary"]

    def test_T06_think_block_stripped(self, parser: JsonOutputParser) -> None:
        decoy = json.dumps({"kind": "summary", "summary": "decoy"})
        text = f"<think>Maybe {decoy}? Let me think.</think>\n{json.dumps(SUMMARY)}"
        out = parser.parse(req(), text)
        assert isinstance(out, SummaryOutput)
        assert out.summary == "adds numbers"

    def test_T06_dangling_close_think(self, parser: JsonOutputParser) -> None:
        # deepseek-r1 templates open <think> in the prompt; the reply only contains the close tag.
        text = f'reasoning {{"kind": "summary", "summary": "decoy"}}</think>{json.dumps(SUMMARY)}'
        out = parser.parse(req(), text)
        assert isinstance(out, SummaryOutput)
        assert out.summary == "adds numbers"

    def test_T06_unterminated_think_is_bad_output(self, parser: JsonOutputParser) -> None:
        text = f"<think>I will answer {json.dumps(SUMMARY)} but I ran out of tokens"
        err = bad(parser, text)
        assert "empty" in err.safe_message

    def test_T06_thinking_variant_tags(self) -> None:
        assert strip_reasoning("<Thinking a='1'>x</Thinking> y <reasoning>z</reasoning>") == "y"

    def test_T06_missing_kind_is_filled(self, parser: JsonOutputParser) -> None:
        out = parser.parse(req(), json.dumps({"summary": "s"}))
        assert isinstance(out, SummaryOutput)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "not json at all",
            '{"kind": "summary", "summary": ',
            "[1, 2, 3]",
            '"just a string"',
            '{"kind": "summary", "summary": NaN}',
            '{"kind": "summary", "summary": "x", "summary": Infinity}',
            "{" * 5000 + "}" * 5000,
            "[" * 100_000,
        ],
    )
    def test_T06_malformed_is_bad_output(self, parser: JsonOutputParser, text: str) -> None:
        bad(parser, text)

    def test_T06_wrong_kind_rejected(self, parser: JsonOutputParser) -> None:
        err = bad(parser, json.dumps({"kind": "review", "findings": []}))
        assert "unexpected output kind" in err.safe_message

    def test_T06_unknown_kind_message_is_truncated(self, parser: JsonOutputParser) -> None:
        err = bad(parser, json.dumps({"kind": "SECRET" * 50, "summary": "x"}))
        assert "SECRET" * 5 not in err.safe_message
        assert len(err.safe_message) < 200

    def test_T06_schema_violation_no_echo(self, parser: JsonOutputParser) -> None:
        text = json.dumps({"kind": "summary", "summary": 42, "leak": "TOPSECRETVALUE"})
        err = bad(parser, text)
        assert "TOPSECRETVALUE" not in err.safe_message
        assert "summary" in err.safe_message

    def test_T06_many_schema_errors_are_summarised(self, parser: JsonOutputParser) -> None:
        findings = [{"severity": "bogus", "title": 1, "detail": 2} for _ in range(5)]
        err = bad(parser, json.dumps({"kind": "review", "findings": findings}), TaskType.REVIEW_CODE)
        assert "more" in err.safe_message
        assert len(err.safe_message) <= 400

    def test_T06_oversize_rejected(self, parser: JsonOutputParser) -> None:
        err = bad(parser, " " * (MAX_INPUT_CHARS + 1))
        assert "too large" in err.safe_message

    def test_T06_patch_and_review(self, parser: JsonOutputParser) -> None:
        p = parser.parse(req(TaskType.PROPOSE_PATCH), json.dumps({"kind": "patch", "diff": "x"}))
        assert isinstance(p, PatchOutput)
        g = parser.parse(req(TaskType.GENERATE_TESTS), json.dumps({"kind": "patch", "diff": "x"}))
        assert isinstance(g, PatchOutput)
        r = parser.parse(req(TaskType.REVIEW_CODE), json.dumps({"kind": "review", "summary": "ok"}))
        assert isinstance(r, ReviewOutput)

    def test_T06_extract_only_checks_shape(self, parser: JsonOutputParser) -> None:
        out = parser.parse(req(TaskType.EXTRACT), json.dumps({"kind": "extract", "data": {"a": 1}}))
        assert isinstance(out, ExtractOutput)
        bad(parser, json.dumps({"kind": "extract", "data": [1]}), TaskType.EXTRACT)

    def test_T06_scan_stops_on_unbalanced(self) -> None:
        with pytest.raises(DelegateError):
            extract_json_object('prefix {"a": 1')

    def test_T06_scan_skips_unparseable_spans(self) -> None:
        assert extract_json_object("x {a} y {'b': 1} z {\"c\": 2}") == {"c": 2}

    @settings(max_examples=200, deadline=None)
    @given(st.text(max_size=400))
    def test_T06_random_text_never_crashes(self, text: str) -> None:
        p = JsonOutputParser()
        result: object
        try:
            result = p.parse(req(), text)
        except DelegateError as e:
            result = e.code
        assert isinstance(result, SummaryOutput) or result is ErrorCode.BAD_OUTPUT

    @settings(max_examples=100, deadline=None)
    @given(st.text(max_size=80), st.text(max_size=80), st.text(max_size=80))
    def test_T06_embedded_object_always_found(self, before: str, summary: str, after: str) -> None:
        def clean(s: str) -> str:
            return s.replace("{", "").replace("<", "").replace("`", "").replace('"', "")

        payload = json.dumps({"kind": "summary", "summary": summary})
        out = JsonOutputParser().parse(req(), f"{clean(before)}\n{payload}\n{clean(after)}")
        assert isinstance(out, SummaryOutput)
        assert out.summary == summary


class TestSchemaAndRepair:
    def test_output_schema_per_kind(self, parser: JsonOutputParser) -> None:
        for tt in TaskType:
            schema = parser.output_json_schema(req(tt))
            assert schema["required"][0] == "kind"
            assert "$defs" not in json.dumps(schema)
            assert "$ref" not in json.dumps(schema)

    def test_review_schema_inlines_nested_models(self, parser: JsonOutputParser) -> None:
        schema = parser.output_json_schema(req(TaskType.REVIEW_CODE))
        finding = schema["properties"]["findings"]["items"]
        assert "severity" in finding["properties"]
        assert finding["properties"]["evidence"]["items"]["properties"]["content_sha256"]

    def test_extract_embeds_request_schema(self, parser: JsonOutputParser) -> None:
        data_schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        schema = parser.output_json_schema(req(TaskType.EXTRACT, output_schema=data_schema))
        assert schema["properties"]["data"] == data_schema
        assert schema["properties"]["kind"] == {"const": "extract", "type": "string"}

    def test_extract_unsupported_schema_rejected(self, parser: JsonOutputParser) -> None:
        with pytest.raises(DelegateError) as ei:
            parser.output_json_schema(req(TaskType.EXTRACT, output_schema={"oneOf": []}))
        assert ei.value.code is ErrorCode.INVALID_INPUT

    def test_repair_prompt_is_bounded(self, parser: JsonOutputParser) -> None:
        text = "<think>" + "R" * 10_000 + "</think>" + "X" * 50_000
        prompt = parser.repair_prompt(req(), text, "E" * 5000)
        assert "R" * 10 not in prompt
        assert prompt.count("X") == 2048
        assert prompt.count("E" * 10) <= 40
        assert '"summary"' in prompt
        assert len(prompt) < 2048 + 400 + 2000

    def test_repair_prompt_with_unsupported_schema_still_builds(self, parser: JsonOutputParser) -> None:
        prompt = parser.repair_prompt(req(TaskType.EXTRACT, output_schema={"anyOf": []}), "x", "bad")
        assert "extract" in prompt
