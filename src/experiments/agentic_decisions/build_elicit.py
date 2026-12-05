"""Multi-turn elicitation probes from the glaive conversations behind the suite.

The single-turn suite asks only for a first move, and on it the students make the
same decisions as their bases. Distillation data for tool use is mostly later turns
(report a result, recover from an error, handle the next request), so these probes
put the model at those points. Earlier turns are glaive's own, identical for every
model, with tools passed natively.

  r<pid>  after the first tool result: write the reply to the user
  x<pid>  the same call, but the tool returned an error
  f<pid>  the conversation up to the next user turn after the result

Sources: the 50 vector_math (p) and 18 tier01 (a) probes, each a pinned glaive row.

usage: build_elicit.py ROWS.json
  ROWS.json maps glaive row index -> row, read from the pinned snapshot
  glaive-function-calling-v2.json @e7f4b645 (the shared HF cache on the GPU host).
  Writes elicit.jsonl.
"""

import json
import re
import sys
from pathlib import Path

from schema import safe_name

HERE = Path(__file__).parent
ROLES = "USER|ASSISTANT|FUNCTION RESPONSE"
TURN = re.compile(rf"({ROLES}):\s*(.*?)(?=\n+(?:{ROLES}):|\Z)", re.S)
SUITE = HERE.parent / "probes" / "agentic_suite.jsonl"
ERROR = '{"error": "Service temporarily unavailable. Please try again later."}'


def turns(chat: str) -> list[tuple[str, str]]:
    return [(r, t.replace("<|endoftext|>", "").strip()) for r, t in TURN.findall(chat)]


def call_of(text: str):
    """glaive writes <functioncall> {"name": ..., "arguments": '{...}'}."""
    m = re.search(r"<functioncall>\s*(\{.*\})\s*$", text, re.S)
    if not m:
        return None
    quoted = re.compile(r"'(\{.*\})'", re.S)  # arguments is a quoted JSON string
    body = quoted.sub(lambda g: json.dumps(g.group(1)), m.group(1))
    call = json.loads(body)
    args = call["arguments"]
    args = json.loads(args) if isinstance(args, str) else args
    return call["name"], args


def conversation(row_turns: list) -> tuple[list[dict], int] | None:
    """OpenAI-style messages; index just after the first tool result, or None."""
    msgs = []
    for role, text in row_turns:
        if role == "USER":
            msgs.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            call = call_of(text)
            if call is None:
                msgs.append({"role": "assistant", "content": text})
                continue
            last = msgs[-1]
            if last["role"] == "assistant" and "tool_calls" not in last:
                msgs.pop()  # glaive's "Let me check." turn before the call
            n = sum(1 for m in msgs if m.get("tool_calls"))
            fn = {"name": safe_name(call[0]), "arguments": call[1]}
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


def main() -> None:
    rows = json.loads(Path(sys.argv[1]).read_text())
    suite = [json.loads(x) for x in SUITE.read_text().splitlines()]
    out, skipped = [], {}
    for p in suite:
        if p["set"] not in ("vector_math", "tier01"):
            continue
        idx = int(re.search(r"(\d+)$", p["source_id"]).group(1))
        conv = conversation(turns(rows[str(idx)]["chat"]))
        if conv is None:
            skipped[p["pid"]] = "no tool call in the conversation"
            continue
        msgs, cut = conv
        base = dict(source_pid=p["pid"], source_id=p["source_id"], tools=p["tools"])
        out.append(
            dict(base, pid="r" + p["pid"], kind="after_result", messages=msgs[:cut])
        )
        err = [dict(m) for m in msgs[:cut]]
        err[-1]["content"] = ERROR
        out.append(dict(base, pid="x" + p["pid"], kind="after_error", messages=err))
        nxt = next(
            (i for i in range(cut, len(msgs)) if msgs[i]["role"] == "user"), None
        )
        if nxt is not None:
            follow = msgs[: nxt + 1]
            out.append(
                dict(base, pid="f" + p["pid"], kind="follow_up", messages=follow)
            )
    lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in out]
    (HERE / "elicit.jsonl").write_text("".join(lines))
    kinds = {}
    for r in out:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(kinds, "skipped", skipped)


if __name__ == "__main__":
    main()
