"""Check tool arguments against a tool's args_schema before the tool runs.

Covers the JSON Schema subset tool arguments use: type, properties,
required, additionalProperties, items and enum. Other keywords are
ignored, so a richer schema is checked only as far as this subset goes.

Messages name fields and expected types, never argument values.
"""

from __future__ import annotations

from typing import Any

_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate_tool_args(args: Any, schema: dict[str, Any] | None) -> list[str]:
    """Return what is wrong with args, or an empty list when they fit."""
    if not schema:
        return []
    return _check(args, schema, path="")


def _check(value: Any, schema: dict[str, Any], path: str) -> list[str]:
    label = path or "arguments"

    expected = schema.get("type")
    if expected is not None:
        names = expected if isinstance(expected, list) else [expected]
        known = [name for name in names if name in _TYPE_CHECKS]
        if known and not any(_TYPE_CHECKS[name](value) for name in known):
            return [f"{label} must be {' or '.join(known)}"]

    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(option) for option in schema["enum"])
        return [f"{label} must be one of: {allowed}"]

    problems: list[str] = []

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"missing required field {_join(path, name)!r}")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    problems.append(f"unexpected field {_join(path, name)!r}")
        for name, field_schema in properties.items():
            if name in value and isinstance(field_schema, dict):
                problems.extend(_check(value[name], field_schema, _join(path, name)))

    items = schema.get("items")
    if isinstance(value, list) and isinstance(items, dict):
        for index, item in enumerate(value):
            problems.extend(_check(item, items, f"{label}[{index}]"))

    return problems


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name
