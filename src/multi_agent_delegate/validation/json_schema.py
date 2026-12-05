"""A small, strict JSON Schema *subset* validator.

No third-party JSON Schema library is available, and the spec (§4 extract_data) requires that
unsupported constructs are rejected rather than silently ignored. ``check_supported`` therefore
whitelists keywords; anything else (``$ref``, ``oneOf``/``anyOf``/``allOf``/``not``,
``patternProperties``, ``pattern``, ``format``, ``if``/``then``/``else``, tuple ``items``, schema-valued
``additionalProperties`` ...) raises ``INVALID_INPUT``.

Supported keywords:
    type (string or non-empty list of: object, array, string, number, integer, boolean, null)
    properties, required, additionalProperties (bool only), items (single schema),
    enum, const, minimum, maximum, minLength, maxLength, minItems, maxItems,
    and the annotations title, description (and ``$schema`` at the root).

Semantics follow JSON Schema draft 2020-12 for these keywords. JSON booleans are never numbers,
``integer`` accepts floats with an integral value (``1.0``), and ``enum``/``const`` use JSON
equality (``true`` != ``1``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from multi_agent_delegate.contracts import DelegateError, ErrorCode

__all__ = [
    "MAX_SCHEMA_DEPTH",
    "MAX_SCHEMA_NODES",
    "SUPPORTED_KEYWORDS",
    "check_supported",
    "is_valid",
    "validate_instance",
]

MAX_SCHEMA_DEPTH = 32
MAX_SCHEMA_NODES = 2000
MAX_ENUM_VALUES = 1000
DEFAULT_MAX_ERRORS = 20

_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean", "null"})
_ANNOTATIONS = frozenset({"title", "description"})
SUPPORTED_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
    }
    | _ANNOTATIONS
)
_NUMERIC_BOUNDS = ("minimum", "maximum")
_COUNT_BOUNDS = ("minLength", "maxLength", "minItems", "maxItems")


def _bad(msg: str) -> DelegateError:
    return DelegateError(ErrorCode.INVALID_INPUT, f"unsupported output schema: {msg}")


def _ptr(path: tuple[str, ...]) -> str:
    return "/" + "/".join(p.replace("~", "~0").replace("/", "~1")[:64] for p in path) if path else "/"


def _is_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return False
    return not isinstance(v, float) or math.isfinite(v)


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def check_supported(
    schema: Any,
    *,
    max_depth: int = MAX_SCHEMA_DEPTH,
    max_nodes: int = MAX_SCHEMA_NODES,
) -> None:
    """Raise ``DelegateError(INVALID_INPUT)`` unless ``schema`` uses only the supported subset and
    stays within the depth/size bounds."""
    nodes = [0]

    def walk(node: Any, path: tuple[str, ...], depth: int) -> None:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            raise _bad(f"more than {max_nodes} schema nodes")
        if depth > max_depth:
            raise _bad(f"nesting deeper than {max_depth} at {_ptr(path)}")
        if not isinstance(node, Mapping):
            raise _bad(f"schema at {_ptr(path)} must be an object")
        for key in node:
            if not isinstance(key, str):
                raise _bad(f"non-string keyword at {_ptr(path)}")
            if key == "$schema" and not path:
                continue
            if key not in SUPPORTED_KEYWORDS:
                raise _bad(f"keyword {key[:40]!r} at {_ptr(path)} is not supported")

        if "type" in node:
            t = node["type"]
            types = [t] if isinstance(t, str) else t
            if not isinstance(types, list) or not types:
                raise _bad(f"'type' at {_ptr(path)} must be a string or non-empty list")
            if any(not isinstance(x, str) or x not in _TYPES for x in types) or len(set(types)) != len(types):
                raise _bad(f"'type' at {_ptr(path)} has unknown or duplicate types")
        for key in _ANNOTATIONS:
            if key in node and not isinstance(node[key], str):
                raise _bad(f"'{key}' at {_ptr(path)} must be a string")
        if "properties" in node:
            props = node["properties"]
            if not isinstance(props, Mapping):
                raise _bad(f"'properties' at {_ptr(path)} must be an object")
            for name, sub in props.items():
                if not isinstance(name, str):
                    raise _bad(f"property name at {_ptr(path)} must be a string")
                walk(sub, (*path, "properties", name), depth + 1)
        if "required" in node:
            req = node["required"]
            if not isinstance(req, list) or any(not isinstance(x, str) for x in req) or len(set(req)) != len(req):
                raise _bad(f"'required' at {_ptr(path)} must be a list of unique strings")
        if "additionalProperties" in node and not isinstance(node["additionalProperties"], bool):
            raise _bad(f"'additionalProperties' at {_ptr(path)} must be a boolean")
        if "items" in node:
            if not isinstance(node["items"], Mapping):
                raise _bad(f"'items' at {_ptr(path)} must be a single schema object")
            walk(node["items"], (*path, "items"), depth + 1)
        if "enum" in node:
            enum = node["enum"]
            if not isinstance(enum, list) or not enum or len(enum) > MAX_ENUM_VALUES:
                raise _bad(f"'enum' at {_ptr(path)} must be a non-empty list (max {MAX_ENUM_VALUES})")
            for v in enum:
                _check_json_value(v, path, 0, max_depth)
        if "const" in node:
            _check_json_value(node["const"], path, 0, max_depth)
        for key in _NUMERIC_BOUNDS:
            if key in node and not _is_number(node[key]):
                raise _bad(f"'{key}' at {_ptr(path)} must be a finite number")
        for key in _COUNT_BOUNDS:
            if key in node and not _is_count(node[key]):
                raise _bad(f"'{key}' at {_ptr(path)} must be a non-negative integer")

    walk(schema, (), 0)


def _check_json_value(v: Any, path: tuple[str, ...], depth: int, max_depth: int) -> None:
    if depth > max_depth:
        raise _bad(f"enum/const value nested too deeply at {_ptr(path)}")
    if v is None or isinstance(v, bool | str):
        return
    if isinstance(v, int | float):
        if not _is_number(v):
            raise _bad(f"non-finite number in enum/const at {_ptr(path)}")
        return
    if isinstance(v, list):
        for x in v:
            _check_json_value(x, path, depth + 1, max_depth)
        return
    if isinstance(v, Mapping):
        for k, x in v.items():
            if not isinstance(k, str):
                raise _bad(f"non-string key in enum/const at {_ptr(path)}")
            _check_json_value(x, path, depth + 1, max_depth)
        return
    raise _bad(f"non-JSON value in enum/const at {_ptr(path)}")


def _json_type_matches(value: Any, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list | tuple)
    if t == "object":
        return isinstance(value, Mapping)
    if t == "number":
        return _is_number(value)
    # integer
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _json_eq(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; 1 == 1.0; arrays/objects compared deeply."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if _is_number(a) and _is_number(b):
        return bool(a == b)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_json_eq(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_json_eq(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    return bool(a == b)


def validate_instance(
    instance: Any,
    schema: Mapping[str, Any],
    *,
    max_errors: int = DEFAULT_MAX_ERRORS,
    check_schema: bool = True,
) -> list[str]:
    """Return a bounded list of human-readable errors (``"<json-pointer>: <problem>"``); empty when
    ``instance`` is valid. Error strings never contain instance values, only locations and schema
    facts. Raises ``INVALID_INPUT`` if the schema is outside the supported subset."""
    if check_schema:
        check_supported(schema)
    errors: list[str] = []

    def err(path: tuple[str, ...], msg: str) -> None:
        if len(errors) < max_errors:
            errors.append(f"{_ptr(path)}: {msg}")

    def walk(value: Any, node: Mapping[str, Any], path: tuple[str, ...]) -> None:
        if len(errors) >= max_errors:
            return
        if "type" in node:
            t = node["type"]
            types = [t] if isinstance(t, str) else list(t)
            if not any(_json_type_matches(value, x) for x in types):
                err(path, f"expected type {'|'.join(types)}")
                return
        if "const" in node and not _json_eq(value, node["const"]):
            err(path, "does not equal const")
        if "enum" in node and not any(_json_eq(value, e) for e in node["enum"]):
            err(path, "not one of the allowed enum values")
        if _is_number(value):
            if "minimum" in node and value < node["minimum"]:
                err(path, f"below minimum {node['minimum']}")
            if "maximum" in node and value > node["maximum"]:
                err(path, f"above maximum {node['maximum']}")
        if isinstance(value, str):
            if "minLength" in node and len(value) < node["minLength"]:
                err(path, f"shorter than minLength {node['minLength']}")
            if "maxLength" in node and len(value) > node["maxLength"]:
                err(path, f"longer than maxLength {node['maxLength']}")
        if isinstance(value, list | tuple):
            if "minItems" in node and len(value) < node["minItems"]:
                err(path, f"fewer than minItems {node['minItems']}")
            if "maxItems" in node and len(value) > node["maxItems"]:
                err(path, f"more than maxItems {node['maxItems']}")
            if "items" in node:
                for i, item in enumerate(value):
                    walk(item, node["items"], (*path, str(i)))
        if isinstance(value, Mapping):
            props: Mapping[str, Any] = node.get("properties", {})
            for name in node.get("required", ()):
                if name not in value:
                    err(path, f"missing required property {name[:64]!r}")
            for key, sub in value.items():
                if key in props:
                    walk(sub, props[key], (*path, str(key)))
                elif node.get("additionalProperties", True) is False:
                    err(path, "additional property not allowed")

    walk(instance, schema, ())
    return errors


def is_valid(instance: Any, schema: Mapping[str, Any]) -> bool:
    return not validate_instance(instance, schema, max_errors=1)
