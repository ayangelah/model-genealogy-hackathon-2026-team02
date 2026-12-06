"""Combine the agentic probe sets into one suite of prompts that split teachers.

Inputs (all committed here):
  agentic_vector_math.jsonl  p150-p199, the vector_math pilot's glaive prompts
                             (copied byte for byte from its prompts.jsonl)
  agentic.jsonl              a000-a049, the tier01 glaive probes
  agentic_quirky.jsonl       q000-q119, BFCL / When2Call / ToolACE / Hermes probes
  agentic_teacher_divergence.json  per-pid teacher divergence (teacher_divergence.py)
  glaive_rows.json           the glaive rows behind the vector_math and tier01
                             probes (index -> row), read from the pinned snapshot
                             glaive-function-calling-v2.json @e7f4b645

Selection:
  vector_math  keep all: every prompt has div >= 0.25 (median 0.66).
  tier01       keep div >= MIN_DIV; most format_strict probes get one answer from
               every teacher. Perturbed probes share a glaive row with an unperturbed
               one; of each surviving group keep only the most divergent.
  quirky       keep all; no teacher answers yet (div is null until screened).
  elicit       multi-turn probes (elicit.py) from the glaive conversation behind each
               kept vector_math and tier01 probe: after the tool result, after a
               tool error, and at the next user turn.

Every record lists `modes`, the ways it can be put to a model, so one run per model
covers every approach without repeating any:
  plain   the single-string `prompt` (tools described in text)
  native  `messages` with `tools` passed natively; single-user-turn probes with tools
  chat    `messages` as given (multi-turn, with tool calls and results), tools native

Pids are unchanged, so existing teacher and student answers join on pid. Every
record carries `messages` and `tools` for rendering through a model's native
tool-calling template; for the two glaive sets they are parsed from the prompt and,
for tier01, from the pinned glaive row (the prompt shows tools as prose).

usage: build_agentic_suite.py   (offline; reads glaive_rows.json)
"""

import hashlib
import json
import re
from pathlib import Path

from build_agentic import parse_tools, render_tool
from elicit import elicit_records

HERE = Path(__file__).parent
GLAIVE_REVISION = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
MIN_DIV = 0.25
VM_SPLIT = "\n\nAvailable tools (JSON):\n"
VM_END = "\n\nRespond with your next step."


def read(name: str) -> list[dict]:
    return [json.loads(x) for x in (HERE / name).read_text().splitlines()]


ROWS = json.loads((HERE / "glaive_rows.json").read_text())


def glaive_row(source_id: str) -> dict:
    return ROWS[re.search(r"(\d+)$", source_id).group(1)]


def modes(r: dict) -> list[str]:
    if r["set"] == "elicit":
        return ["chat"]
    native = bool(r["tools"]) and [m["role"] for m in r["messages"]] == ["user"]
    return ["plain", "native"] if native else ["plain"]


def vector_math_record(p: dict) -> dict:
    task, rest = p["prompt"].split(VM_SPLIT, 1)
    tools_json, tail = rest.rsplit(VM_END, 1)
    assert tail == ""
    tools = json.loads(tools_json)
    assert f"{task}{VM_SPLIT}{json.dumps(tools, indent=2)}{VM_END}" == p["prompt"]
    return dict(
        p,
        set="vector_math",
        category="glaive_next_step",
        messages=[{"role": "user", "content": task}],
        tools=tools,
    )


def tier01_record(p: dict) -> dict:
    tools = parse_tools(glaive_row(p["source_id"])["system"])
    if p["category"] == "perturbed_reorder":
        tools = tools[::-1]
    listing = "\n".join(render_tool(t) for t in tools)
    assert listing in p["prompt"], p["pid"]
    user = re.search(r"User request: (.*?)(?:\n\n|$)", p["prompt"], re.S).group(1)
    messages = [{"role": "user", "content": user}]
    return dict(p, set="tier01", messages=messages, tools=tools)


def main() -> None:
    div = json.loads((HERE / "agentic_teacher_divergence.json").read_text())
    kept, dropped = [], {}

    kept += [vector_math_record(p) for p in read("agentic_vector_math.jsonl")]

    groups: dict[str, list[dict]] = {}
    for p in read("agentic.jsonl"):
        if div[p["pid"]]["div"] < MIN_DIV:
            dropped[p["pid"]] = f"teacher div {div[p['pid']]['div']:.2f} < {MIN_DIV}"
        else:
            groups.setdefault(p["source_id"], []).append(p)
    for group in groups.values():
        group.sort(key=lambda p: -div[p["pid"]]["div"])
        kept.append(tier01_record(group[0]))
        for p in group[1:]:
            dropped[p["pid"]] = f"same glaive row as {group[0]['pid']}, less divergent"

    kept += [dict(p, set="quirky") for p in read("agentic_quirky.jsonl")]
    kept += [
        e
        for p in kept
        if p["set"] in ("vector_math", "tier01")
        for e in elicit_records(p, glaive_row(p["source_id"])["chat"])
    ]

    for r in kept:
        r["teacher_div"] = div[r["pid"]]["div"] if r["pid"] in div else None
        r["modes"] = modes(r)
    kept.sort(key=lambda r: r["pid"])
    assert len({r["pid"] for r in kept}) == len(kept)
    out = HERE / "agentic_suite.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    inputs = (
        "agentic_vector_math.jsonl",
        "agentic.jsonl",
        "agentic_quirky.jsonl",
        "agentic_teacher_divergence.json",
        "glaive_rows.json",
    )
    counts: dict[str, int] = {}
    for r in kept:
        counts[r["set"]] = counts.get(r["set"], 0) + 1
    manifest = dict(
        builder="build_agentic_suite.py",
        min_div=MIN_DIV,
        glaive_revision=GLAIVE_REVISION,
        inputs={n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in inputs},
        kept_by_set=counts,
        dropped=dropped,
        files={
            "agentic_suite.jsonl": dict(
                sha256=hashlib.sha256(out.read_bytes()).hexdigest(), count=len(kept)
            )
        },
    )
    (HERE / "MANIFEST_agentic_suite.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(counts, "dropped", len(dropped))


if __name__ == "__main__":
    main()
