"""JSON paths like ``line_items[2].amount`` over extracted data."""

from __future__ import annotations

import re
from typing import Any

_SEGMENT = re.compile(r"([^.\[\]]+)|\[(\d+)\]")
_MISSING = object()


def _is_free_form(data: dict) -> bool:
    fields = data.get("fields")
    return set(data) == {"fields"} and isinstance(fields, list) and all(
        isinstance(f, dict) and "name" in f for f in fields
    )


def resolve(data: dict, path: str) -> tuple[bool, Any]:
    """(found, value). Free-form results are addressed by entry name."""
    node: Any = data
    for key, index in _SEGMENT.findall(path):
        if key and isinstance(node, dict) and key in node:
            node = node[key]
        elif index and isinstance(node, list) and int(index) < len(node):
            node = node[int(index)]
        else:
            node = _MISSING
            break
    if node is not _MISSING:
        return True, node
    if _is_free_form(data):
        for f in data["fields"]:
            if f["name"] == path:
                return True, f.get("value")
    return False, None


def leaf_paths(data: dict) -> list[str]:
    """Paths of every non-null scalar value (free-form: names with a value)."""
    if _is_free_form(data):
        return [f["name"] for f in data["fields"] if f.get("value") is not None]
    out: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif node is not None:
            out.append(path)

    walk(data, "")
    return out


def covers(source_path: str, leaf: str) -> bool:
    """A source for ``line_items[0]`` also covers ``line_items[0].amount``."""
    return leaf == source_path or leaf.startswith(source_path + ".") or leaf.startswith(source_path + "[")


def assign(data: dict, path: str, value: Any, create: bool = False) -> bool:
    """Set the value at ``path`` in place; False if the path does not exist.

    With ``create``, missing object keys (and null objects) along the path are
    created; list items never are.
    """
    node: Any = data
    segments = _SEGMENT.findall(path)
    for i, (key, index) in enumerate(segments):
        last = i == len(segments) - 1
        if key and isinstance(node, dict) and (key in node or create):
            if last:
                node[key] = value
                return True
            if create and node.get(key) is None:
                node[key] = {}
            node = node[key]
        elif index and isinstance(node, list) and int(index) < len(node):
            if last:
                node[int(index)] = value
                return True
            node = node[int(index)]
        else:
            break
    if _is_free_form(data):
        for f in data["fields"]:
            if f["name"] == path:
                f["value"] = value
                return True
    return False


def _non_null(schema: dict) -> dict:
    """The non-null branch of a nullable schema (anyOf [X, null] or type [X, "null"])."""
    branches = [b for b in schema.get("anyOf", []) if b.get("type") != "null"]
    if len(branches) == 1:
        return _non_null(branches[0])
    t = schema.get("type")
    if isinstance(t, list):
        rest = [x for x in t if x != "null"]
        if len(rest) == 1:
            return {**schema, "type": rest[0]}
    return schema


def empty_fields(data: dict, schema: dict) -> list[tuple[str, str, str | None]]:
    """(path, type, format) of every scalar field the schema defines that has no value.

    Walks into objects (even null ones) and existing list items, so a user can fill
    in what the model left empty; it never proposes new list items. Free-form data
    lists its entries without a value.
    """
    if _is_free_form(data):
        return [(f["name"], "string", None) for f in data["fields"] if f.get("value") is None]
    out: list[tuple[str, str, str | None]] = []

    def walk(node: Any, sub: dict, path: str) -> None:
        sub = _non_null(sub)
        if "properties" in sub:
            for k, child in sub["properties"].items():
                value = node.get(k) if isinstance(node, dict) else None
                walk(value, child, f"{path}.{k}" if path else k)
        elif sub.get("type") == "array" or "items" in sub:
            if isinstance(node, list) and isinstance(sub.get("items"), dict):
                for i, item in enumerate(node):
                    walk(item, sub["items"], f"{path}[{i}]")
        elif node is None and sub.get("type") in ("string", "number", "integer", "boolean"):
            out.append((path, sub["type"], sub.get("format")))

    walk(data, schema, "")
    return out
