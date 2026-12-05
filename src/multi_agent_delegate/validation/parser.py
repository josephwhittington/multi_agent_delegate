"""Turn raw model text into a typed ``TaskOutput`` (``contracts.OutputParser``).

The text is untrusted data. It is never executed or followed; we only search it for one JSON
object. Search order:

1. reasoning blocks (``<think>...</think>``, as emitted by qwen3 / deepseek-r1) are removed;
2. the whole remaining text;
3. fenced code blocks (```` ```json ```` first, then any fence);
4. the first balanced top-level ``{...}`` object (string-aware scan).

The first candidate that decodes to a JSON object is validated as the output kind expected for the
task type (``EXPECTED_OUTPUT_KIND``). Every failure raises ``DelegateError(BAD_OUTPUT,
retryable=True)`` with a short message that never echoes more than a few characters of model text.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from multi_agent_delegate.contracts import (
    EXPECTED_OUTPUT_KIND,
    ClassifyOutput,
    CodeOutput,
    DelegateError,
    ErrorCode,
    ExplanationOutput,
    ExtractOutput,
    LogAnalysisOutput,
    PatchOutput,
    ReviewOutput,
    SummaryOutput,
    TaskOutput,
    TaskRequest,
    TaskType,
    TextOutput,
)

from .json_schema import check_supported

__all__ = [
    "MAX_INPUT_CHARS",
    "MAX_REPAIR_ECHO_CHARS",
    "OUTPUT_MODELS",
    "JsonOutputParser",
    "extract_json_object",
    "strip_reasoning",
]

#: Model text larger than this is rejected outright (bounded work on hostile input).
MAX_INPUT_CHARS = 1_000_000
#: How much of the previous reply a repair prompt echoes back.
MAX_REPAIR_ECHO_CHARS = 2048
_MAX_ERROR_CHARS = 400
_MAX_SCAN_STARTS = 32
_MAX_SCAN_STEPS = 2_000_000

OUTPUT_MODELS: dict[str, type[BaseModel]] = {
    "summary": SummaryOutput,
    "extract": ExtractOutput,
    "classify": ClassifyOutput,
    "explanation": ExplanationOutput,
    "review": ReviewOutput,
    "patch": PatchOutput,
    "code": CodeOutput,
    "log_analysis": LogAnalysisOutput,
    "text": TextOutput,
}

_THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE = re.compile(r"</(?:think|thinking|reasoning)\s*>", re.IGNORECASE)
_THINK_OPEN = re.compile(r"<(?:think|thinking|reasoning)\b[^>]*>", re.IGNORECASE)
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_OUTPUT_ADAPTER: TypeAdapter[TaskOutput] = TypeAdapter(TaskOutput)


def _bad(msg: str) -> DelegateError:
    return DelegateError(ErrorCode.BAD_OUTPUT, msg[:_MAX_ERROR_CHARS], retryable=True)


def _snippet(value: object, n: int = 24) -> str:
    s = str(value)
    return repr(s[:n] + ("..." if len(s) > n else ""))


def strip_reasoning(text: str) -> str:
    """Remove reasoning blocks. A dangling ``</think>`` (template opened the block) drops
    everything before it; a dangling ``<think>`` (truncated reasoning) drops everything after."""
    text = _THINK_BLOCK.sub("", text)
    closes = list(_THINK_CLOSE.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    m = _THINK_OPEN.search(text)
    if m:
        text = text[: m.start()]
    return text.strip()


def _loads_object(candidate: str) -> dict[str, Any] | None:
    def no_constants(name: str) -> Any:
        raise ValueError(f"non-JSON constant {name}")

    try:
        value = json.loads(candidate, parse_constant=no_constants)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _balanced_objects(text: str) -> Iterator[str]:
    """Up to ``_MAX_SCAN_STARTS`` balanced ``{...}`` spans, string/escape aware, in order. Total
    scanning work is bounded by ``_MAX_SCAN_STEPS`` characters."""
    start = text.find("{")
    attempts = 0
    steps = 0
    while start != -1 and attempts < _MAX_SCAN_STARTS:
        attempts += 1
        depth = 0
        in_str = False
        esc = False
        end = -1
        for i in range(start, len(text)):
            steps += 1
            if steps > _MAX_SCAN_STEPS:
                return
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            return  # unbalanced from here on: no later start can close either
        yield text[start : end + 1]
        start = text.find("{", start + 1)


def extract_json_object(text: str) -> dict[str, Any]:
    """Find the first JSON object in model text. Raises BAD_OUTPUT if there is none."""
    if len(text) > MAX_INPUT_CHARS:
        raise _bad(f"output too large ({len(text)} chars > {MAX_INPUT_CHARS})")
    body = strip_reasoning(text)
    if not body:
        raise _bad("output is empty after removing reasoning blocks")
    candidates: list[str] = [body]
    fences = list(_FENCE.finditer(body))
    candidates += [m.group(2) for m in fences if m.group(1).lower() == "json"]
    candidates += [m.group(2) for m in fences if m.group(1).lower() != "json"]
    for cand in candidates:
        obj = _loads_object(cand.strip())
        if obj is not None:
            return obj
    for cand in _balanced_objects(body):
        obj = _loads_object(cand)
        if obj is not None:
            return obj
    raise _bad("no JSON object found in output")


def _summarise_validation_error(e: ValidationError) -> str:
    parts: list[str] = []
    for item in e.errors(include_url=False, include_input=False)[:5]:
        loc = ".".join(str(x)[:32] for x in item.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {item.get('type', 'invalid')}")
    more = e.error_count() - len(parts)
    return "; ".join(parts) + (f"; +{more} more" if more > 0 else "")


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic emits ``$defs``/``$ref``; inline them so simple structured-output backends work.
    The output models are not recursive, so this terminates."""
    defs: dict[str, Any] = schema.pop("$defs", {})

    def sub(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = copy.deepcopy(defs[ref.removeprefix("#/$defs/")])
                rest = {k: v for k, v in node.items() if k != "$ref"}
                return sub({**target, **rest})
            return {k: sub(v) for k, v in node.items()}
        if isinstance(node, list):
            return [sub(x) for x in node]
        return node

    result: dict[str, Any] = sub(schema)
    return result


class JsonOutputParser:
    """``contracts.OutputParser`` for JSON-object model replies."""

    def __init__(self, *, max_repair_echo_chars: int = MAX_REPAIR_ECHO_CHARS) -> None:
        self._max_echo = max_repair_echo_chars

    def parse(self, request: TaskRequest, text: str) -> TaskOutput:
        expected = EXPECTED_OUTPUT_KIND[request.task_type]
        obj = extract_json_object(text)
        kind = obj.get("kind", expected)
        if kind != expected:
            raise _bad(f"unexpected output kind {_snippet(kind)}; expected {expected!r}")
        obj = {**obj, "kind": expected}
        try:
            out = _OUTPUT_ADAPTER.validate_python(obj)
        except ValidationError as e:
            raise _bad(f"output failed {expected!r} schema: {_summarise_validation_error(e)}") from e
        except (ValueError, TypeError, RecursionError) as e:  # pragma: no cover - defensive
            raise _bad(f"output failed {expected!r} schema") from e
        return out

    def output_json_schema(self, request: TaskRequest) -> dict[str, Any]:
        """JSON schema of the expected output kind; for extract tasks ``data`` is constrained by
        ``request.output_schema`` (which must be in the supported subset, else INVALID_INPUT)."""
        kind = EXPECTED_OUTPUT_KIND[request.task_type]
        schema = _inline_refs(copy.deepcopy(OUTPUT_MODELS[kind].model_json_schema()))
        required = list(schema.get("required", []))
        if "kind" not in required:
            required.insert(0, "kind")
        schema["required"] = required
        schema["properties"]["kind"] = {"const": kind, "type": "string"}
        if request.task_type is TaskType.EXTRACT and request.output_schema is not None:
            check_supported(request.output_schema)
            schema["properties"]["data"] = copy.deepcopy(request.output_schema)
        return schema

    def repair_prompt(self, request: TaskRequest, text: str, error: str) -> str:
        """One bounded follow-up message: the error, the schema, and a capped, clearly-delimited
        echo of the previous reply (data, not instructions)."""
        try:
            schema_text = json.dumps(self.output_json_schema(request), separators=(",", ":"), sort_keys=True)
        except DelegateError:
            schema_text = json.dumps({"type": "object", "properties": {"kind": {"const": request.task_type}}})
        previous = strip_reasoning(text[:MAX_INPUT_CHARS])[: self._max_echo]
        return (
            f"Your previous reply could not be accepted: {error[:_MAX_ERROR_CHARS]}\n"
            "Reply with exactly one JSON object and nothing else (no prose, no markdown fences) that "
            f"matches this JSON schema:\n{schema_text}\n"
            f"Previous reply, truncated to {self._max_echo} characters, for reference only:\n"
            f"<<<\n{previous}\n>>>"
        )
