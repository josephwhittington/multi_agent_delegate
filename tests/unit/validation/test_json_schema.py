"""Strict JSON Schema subset: supported constructs validate, unsupported ones are rejected."""

from __future__ import annotations

from typing import Any

import pytest

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.validation.json_schema import (
    MAX_SCHEMA_DEPTH,
    check_supported,
    is_valid,
    validate_instance,
)

PERSON: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Person",
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 10, "description": "name"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "score": {"type": ["number", "null"]},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        "role": {"enum": ["admin", "user", 1, None]},
        "version": {"const": 2},
        "active": {"type": "boolean"},
        "meta": {"type": "object", "additionalProperties": True},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


class TestSupportedConstructs:
    def test_valid_instance(self) -> None:
        inst = {
            "name": "ada",
            "age": 36,
            "score": None,
            "tags": ["x"],
            "role": "admin",
            "version": 2,
            "active": True,
            "meta": {"anything": [1, 2]},
        }
        assert validate_instance(inst, PERSON) == []
        assert is_valid(inst, PERSON)

    @pytest.mark.parametrize(
        ("inst", "fragment"),
        [
            ({"age": 1}, "missing required property 'name'"),
            ({"name": "", "age": 1}, "shorter than minLength"),
            ({"name": "x" * 11, "age": 1}, "longer than maxLength"),
            ({"name": "a", "age": -1}, "below minimum"),
            ({"name": "a", "age": 151}, "above maximum"),
            ({"name": "a", "age": 1.5}, "expected type integer"),
            ({"name": "a", "age": True}, "expected type integer"),
            ({"name": "a", "age": 1, "score": "1"}, "expected type number|null"),
            ({"name": "a", "age": 1, "score": True}, "expected type number|null"),
            ({"name": "a", "age": 1, "tags": []}, "fewer than minItems"),
            ({"name": "a", "age": 1, "tags": ["a", "b", "c", "d"]}, "more than maxItems"),
            ({"name": "a", "age": 1, "tags": [1]}, "/tags/0: expected type string"),
            ({"name": "a", "age": 1, "role": "root"}, "not one of the allowed enum values"),
            ({"name": "a", "age": 1, "role": True}, "not one of the allowed enum values"),
            ({"name": "a", "age": 1, "version": 3}, "does not equal const"),
            ({"name": "a", "age": 1, "version": True}, "does not equal const"),
            ({"name": "a", "age": 1, "extra": 1}, "additional property not allowed"),
            ({"name": "a", "age": 1, "active": 1}, "expected type boolean"),
            ({"name": "a", "age": 1, "meta": []}, "expected type object"),
            ([], "expected type object"),
        ],
    )
    def test_invalid_instances(self, inst: Any, fragment: str) -> None:
        errors = validate_instance(inst, PERSON)
        assert errors
        assert any(fragment in e for e in errors), errors

    def test_integer_accepts_integral_float_and_enum_uses_json_equality(self) -> None:
        assert is_valid(3.0, {"type": "integer"})
        assert is_valid(1.0, {"enum": [1]})
        assert not is_valid(1, {"enum": [True]})
        assert is_valid([1, {"a": None}], {"const": [1, {"a": None}]})
        assert not is_valid([1, {"a": None}], {"const": [1, {"a": 0}]})
        assert not is_valid([1], {"const": [1, 2]})
        assert not is_valid("1", {"const": 1})
        assert is_valid(None, {"type": "null"})
        assert is_valid(float("nan"), {})
        assert not is_valid(float("nan"), {"type": "number"})

    def test_errors_are_bounded_and_do_not_echo_values(self) -> None:
        schema = {"type": "array", "items": {"type": "string"}}
        errors = validate_instance(list(range(100)), schema, max_errors=5)
        assert len(errors) == 5
        secret = {"type": "object", "properties": {"k": {"maxLength": 1}}}
        assert all("TOPSECRET" not in e for e in validate_instance({"k": "TOPSECRET"}, secret))

    def test_pointer_escaping(self) -> None:
        schema = {"type": "object", "properties": {"a/b~c": {"type": "string"}}}
        assert validate_instance({"a/b~c": 1}, schema) == ["/a~1b~0c: expected type string"]


class TestUnsupportedConstructs:
    @pytest.mark.parametrize(
        "schema",
        [
            {"$ref": "#/defs/x"},
            {"oneOf": [{"type": "string"}]},
            {"anyOf": [{"type": "string"}]},
            {"allOf": [{"type": "string"}]},
            {"not": {"type": "string"}},
            {"type": "object", "patternProperties": {"^a": {}}},
            {"type": "string", "format": "email"},
            {"type": "string", "pattern": "^a"},
            {"if": {}, "then": {}, "else": {}},
            {"type": "object", "additionalProperties": {"type": "string"}},
            {"type": "array", "items": [{"type": "string"}]},
            {"type": "array", "prefixItems": [{"type": "string"}]},
            {"$defs": {}},
            {"type": "object", "properties": {"a": {"$schema": "x"}}},
            {"type": "object", "dependentRequired": {}},
            {"type": "uuid"},
            {"type": []},
            {"type": ["string", "string"]},
            {"type": 3},
            {"properties": []},
            {"properties": {"a": 1}},
            {"properties": {1: {}}},
            {"required": "a"},
            {"required": ["a", "a"]},
            {"enum": []},
            {"enum": [float("inf")]},
            {"enum": [object()]},
            {"enum": [{1: 2}]},
            {"const": [{"a": float("nan")}]},
            {"minimum": "1"},
            {"minimum": True},
            {"maximum": float("inf")},
            {"minLength": -1},
            {"maxItems": 1.5},
            {"title": 1},
            {"default": 1},
            [],
            "string",
            {1: "x"},
        ],
    )
    def test_rejected(self, schema: Any) -> None:
        with pytest.raises(DelegateError) as ei:
            check_supported(schema)
        assert ei.value.code is ErrorCode.INVALID_INPUT
        assert not ei.value.retryable

    def test_validate_instance_checks_schema_first(self) -> None:
        with pytest.raises(DelegateError):
            validate_instance({}, {"oneOf": []})

    def test_depth_bound(self) -> None:
        schema: dict[str, Any] = {"type": "string"}
        for _ in range(MAX_SCHEMA_DEPTH + 1):
            schema = {"type": "array", "items": schema}
        with pytest.raises(DelegateError, match="deeper"):
            check_supported(schema)

    def test_node_bound(self) -> None:
        schema = {"type": "object", "properties": {f"p{i}": {"type": "string"} for i in range(50)}}
        check_supported(schema)
        with pytest.raises(DelegateError, match="nodes"):
            check_supported(schema, max_nodes=10)

    def test_nested_enum_value_depth_bound(self) -> None:
        value: Any = 1
        for _ in range(MAX_SCHEMA_DEPTH + 2):
            value = [value]
        with pytest.raises(DelegateError, match="nested too deeply"):
            check_supported({"const": value})
