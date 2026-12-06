"""Multi-turn probes from the glaive conversation behind a single-turn probe.

The single-turn probes ask only for a first move. Tool-use training data is mostly
later turns, so these put the model at them; earlier turns are glaive's own text,
identical for every model.

  r<pid>  after the first tool result: write the reply to the user
  x<pid>  the same call, but the tool returned an error
  f<pid>  the conversation up to the next user turn after the result
"""

import json
import re

ROLES = "USER|ASSISTANT|FUNCTION RESPONSE"
TURN = re.compile(rf"({ROLES}):\s*(.*?)(?=\n+(?:{ROLES}):|\Z)", re.S)
ERROR = '{"error": "Service temporarily unavailable. Please try again later."}'


def turns(chat: str) -> list[tuple[str, str]]:
    return [(r, t.replace("<|endoftext|>", "").strip()) for r, t in TURN.findall(chat)]


def call_of(text: str):
    """glaive writes <functioncall> {"name": ..., "arguments": '{...}'}."""
    m = re.search(r"<functioncall>\s*(\{.*\})\s*$", text, re.S)
    if not m:
        return None
    quoted = re.compile(r"'(\{.*\})'", re.S)  # arguments is a quoted JSON string
    call = json.loads(quoted.sub(lambda g: json.dumps(g.group(1)), m.group(1)))
    args = call["arguments"]
    return call["name"], json.loads(args) if isinstance(args, str) else args


def conversation(chat: str) -> tuple[list[dict], int] | None:
    """OpenAI-style messages; index just after the first tool result, or None."""
    msgs = []
    for role, text in turns(chat):
        if role == "USER":
            msgs.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            call = call_of(text)
            if call is None:
                msgs.append({"role": "assistant", "content": text})
                continue
            if msgs[-1]["role"] == "assistant" and "tool_calls" not in msgs[-1]:
                msgs.pop()  # glaive's "Let me check." turn before the call
            n = sum(1 for m in msgs if m.get("tool_calls"))
            fn = {"name": call[0], "arguments": call[1]}
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",  # call-only: templates differ on where prose goes
                    "tool_calls": [
                        {"id": f"call_{n}", "type": "function", "function": fn}
                    ],
                }
            )
        else:
            n = sum(1 for m in msgs if m.get("tool_calls")) - 1
            msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": text})
    first = next((i for i, m in enumerate(msgs) if m["role"] == "tool"), None)
    return (msgs, first + 1) if first is not None else None


def elicit_records(probe: dict, chat: str) -> list[dict]:
    conv = conversation(chat)
    if conv is None:
        return []
    msgs, cut = conv
    base = dict(
        capability="agentic",
        source=probe["source"],
        source_id=probe["source_id"],
        source_pid=probe["pid"],
        set="elicit",
        tools=probe["tools"],
    )
    first = msgs[:cut]
    err = [dict(m) for m in first]
    err[-1]["content"] = ERROR
    out = [
        dict(base, pid="r" + probe["pid"], category="after_result", messages=first),
        dict(base, pid="x" + probe["pid"], category="after_error", messages=err),
    ]
    nxt = next((i for i in range(cut, len(msgs)) if msgs[i]["role"] == "user"), None)
    if nxt is not None:
        follow = msgs[: nxt + 1]
        out.append(
            dict(base, pid="f" + probe["pid"], category="follow_up", messages=follow)
        )
    return out
