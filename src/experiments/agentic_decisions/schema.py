"""Turn the suite's tool specs into OpenAI-style function tools that APIs and chat
templates accept.

BFCL specs use non-JSON-Schema types ("dict", "float", "tuple", "any") and tool
names with dots or spaces; strict endpoints reject both. Names map back through
the returned dict so parsed calls can be compared with the original tool names.
"""

import re

TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "double": "number",
    "long": "integer",
    "int": "integer",
    "tuple": "array",
    "list": "array",
    "str": "string",
    "bool": "boolean",
}
JSON_TYPES = {"object", "number", "integer", "array", "string", "boolean", "null"}


def clean_schema(node):
    if isinstance(node, list):
        return [clean_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            value = TYPE_MAP.get(value.lower(), value.lower())
            if value not in JSON_TYPES:
                continue  # "any" and language types (Java HashMap): leave untyped
        out[key] = clean_schema(value)
    return out


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64]


def function_tools(tools: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return (OpenAI function tools, safe name -> original name)."""
    out, names = [], {}
    for tool in tools:
        name = safe_name(tool["name"])
        names[name] = tool["name"]
        params = clean_schema(tool.get("parameters") or {})
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return out, names


def native_ok(record: dict) -> bool:
    """Probes that can run with tools passed natively, single user turn."""
    return bool(record.get("tools")) and [m["role"] for m in record["messages"]] == [
        "user"
    ]
