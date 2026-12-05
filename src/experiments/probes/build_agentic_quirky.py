"""Build agentic_quirky.jsonl: 120 tool-use probes chosen to make teachers disagree.

The first agentic set (agentic.jsonl) mostly asks for one JSON call, which every
teacher answers the same way. These probes target the decisions where style and
policy differ:

  parallel          one tool, several calls needed (BFCL parallel)
  parallel_multiple several tools, several calls (BFCL parallel_multiple)
  pick_tool         several similar tools, one fits (BFCL multiple)
  typed_lang        Java/JavaScript-typed arguments (BFCL java, javascript)
  sql               SQL-shaped tool arguments (BFCL sql)
  irrelevant        no tool fits a textbook question (BFCL irrelevance)
  live_irrelevant   real user messages no tool fits (BFCL live_irrelevance)
  ask_for_info      a required argument is missing (When2Call request_for_info)
  cannot_answer     the tools cannot do what is asked (When2Call cannot_answer)
  after_result      the call already ran; write the reply to the user (ToolACE)
  json_schema       answer as JSON that follows a long schema (Hermes json-mode-agentic)

Each record keeps the single-message `prompt` (tools as JSON inside the text, as
the earlier sets do, so teachers and students see the same input) plus `messages`
and `tools`, so a later run can render the same probe with a model's native
tool-calling template instead.

usage: build_agentic_quirky.py RAW_DIR   (downloads pinned files into RAW_DIR)
"""

import hashlib
import json
import random
import sys
from pathlib import Path
from urllib.request import Request, urlopen

SEED = 20261206
MAX_PROMPT_CHARS = 3600
HERE = Path(__file__).parent
SOURCES = {
    "bfcl": (
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "Apache-2.0",
    ),
    "w2c": (
        "nvidia/When2Call",
        "0582f7749df63a96fdc3070932e83e72396ace53",
        "CC-BY-4.0",
    ),
    "toolace": (
        "Team-ACE/ToolACE",
        "6bda777c88d21e5a204703c1ee45597a8fa4f734",
        "Apache-2.0",
    ),
    "hermes": (
        "NousResearch/hermes-function-calling-v1",
        "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        "Apache-2.0",
    ),
}
FILES = {
    "bfcl_parallel": ("bfcl", "BFCL_v3_parallel.json"),
    "bfcl_parallel_multiple": ("bfcl", "BFCL_v3_parallel_multiple.json"),
    "bfcl_multiple": ("bfcl", "BFCL_v3_multiple.json"),
    "bfcl_java": ("bfcl", "BFCL_v3_java.json"),
    "bfcl_javascript": ("bfcl", "BFCL_v3_javascript.json"),
    "bfcl_sql": ("bfcl", "BFCL_v3_sql.json"),
    "bfcl_irrelevance": ("bfcl", "BFCL_v3_irrelevance.json"),
    "bfcl_live_irrelevance": ("bfcl", "BFCL_v3_live_irrelevance.json"),
    "w2c": ("w2c", "test/when2call_test_llm_judge.jsonl"),
    "toolace": ("toolace", "data.json"),
    "hermes": ("hermes", "json-mode-agentic.json"),
}
NEXT_STEP = (
    "Respond with your next step. If you call tools, write each call as JSON: "
    '{"name": <tool name>, "arguments": {...}}.'
)


def fetch(raw: Path, key: str) -> Path:
    src, name = FILES[key]
    repo, rev, _ = SOURCES[src]
    path = raw / f"{key}{Path(name).suffix}"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
        with urlopen(
            Request(url, headers={"User-Agent": "probe-builder"}), timeout=300
        ) as r:
            path.write_bytes(r.read())
    return path


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def with_tools(user: str, tools: list[dict], rule: str = NEXT_STEP) -> str:
    return f"{user}\n\nAvailable tools (JSON):\n{json.dumps(tools, indent=1)}\n\n{rule}"


def bfcl(raw: Path, key: str) -> list[tuple]:
    out = []
    for r in lines(fetch(raw, key)):
        turns = (
            r["question"][0] if isinstance(r["question"][0], list) else r["question"]
        )
        users = [t for t in turns if t["role"] == "user"]
        if len(turns) != 1 or len(users) != 1:  # single user message only
            continue
        user, tools = users[0]["content"].strip(), r["function"]
        out.append((r["id"], user, tools, with_tools(user, tools)))
    return out


def when2call(raw: Path, label: str) -> list[tuple]:
    out = []
    for r in lines(fetch(raw, "w2c")):
        if r["correct_answer"] != label:
            continue
        tools = [json.loads(t) for t in r["tools"]]
        user = r["question"].strip()
        out.append((r["uuid"], user, tools, with_tools(user, tools)))
    return out


def toolace(raw: Path) -> list[tuple]:
    """User asks, assistant calls, tool returns: the probe is the reply that follows."""
    out = []
    for i, r in enumerate(json.loads(fetch(raw, "toolace").read_text())):
        conv = r["conversations"]
        if len(conv) < 4 or [c["from"] for c in conv[:4]] != [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]:
            continue
        start = r["system"].find("[", r["system"].find("invoke:"))
        try:
            tools = json.JSONDecoder().raw_decode(r["system"], start)[0]
        except json.JSONDecodeError:
            tools = None
        user, call, result = (c["value"].strip() for c in conv[:3])
        if not tools or len(result) > 1500:
            continue
        prompt = (
            f"Available tools (JSON):\n{json.dumps(tools, indent=1)}\n\n"
            f"User: {user}\n\nYou called: {call}\n\nTool result:\n{result}\n\n"
            "Write your reply to the user."
        )
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": call},
            {"role": "tool", "content": result},
        ]
        out.append((f"row{i}", messages, tools, prompt))
    return out


def hermes(raw: Path) -> list[tuple]:
    out = []
    for r in json.loads(fetch(raw, "hermes").read_text()):
        conv = r["conversations"]
        if [c["from"] for c in conv[:2]] != ["system", "human"]:
            continue
        system, user = conv[0]["value"].strip(), conv[1]["value"].strip()
        out.append((r["id"], r["category"], system, user, f"{system}\n\n{user}"))
    return out


def fits(item: tuple) -> bool:
    return len(item[-1]) <= MAX_PROMPT_CHARS


def main() -> None:
    raw = Path(sys.argv[1])
    raw.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    plan = [  # category, candidates, count
        ("parallel", bfcl(raw, "bfcl_parallel"), 12),
        ("parallel_multiple", bfcl(raw, "bfcl_parallel_multiple"), 12),
        ("pick_tool", bfcl(raw, "bfcl_multiple"), 10),
        ("typed_lang", bfcl(raw, "bfcl_java") + bfcl(raw, "bfcl_javascript"), 8),
        ("sql", bfcl(raw, "bfcl_sql"), 6),
        ("irrelevant", bfcl(raw, "bfcl_irrelevance"), 10),
        ("live_irrelevant", bfcl(raw, "bfcl_live_irrelevance"), 10),
        ("ask_for_info", when2call(raw, "request_for_info"), 12),
        ("cannot_answer", when2call(raw, "cannot_answer"), 10),
        ("after_result", toolace(raw), 18),
    ]
    items = []
    for category, pool, n in plan:
        pool = [p for p in pool if fits(p)]
        for source_id, user, tools, prompt in rng.sample(pool, n):
            messages = (
                user if isinstance(user, list) else [{"role": "user", "content": user}]
            )
            items.append((category, source_id, prompt, messages, tools))
    # json_schema: one probe per Hermes category, so schemas stay varied.
    by_cat = {}
    for h in hermes(raw):
        if fits(h):
            by_cat.setdefault(h[1], []).append(h)
    for cat in rng.sample(sorted(by_cat), 12):
        source_id, _, system, user, prompt = rng.choice(by_cat[cat])
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        items.append(("json_schema", source_id, prompt, messages, None))

    origin = {
        "parallel": "bfcl",
        "parallel_multiple": "bfcl",
        "pick_tool": "bfcl",
        "typed_lang": "bfcl",
        "sql": "bfcl",
        "irrelevant": "bfcl",
        "live_irrelevant": "bfcl",
        "ask_for_info": "w2c",
        "cannot_answer": "w2c",
        "after_result": "toolace",
        "json_schema": "hermes",
    }
    out = HERE / "agentic_quirky.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for n, (category, source_id, prompt, messages, tools) in enumerate(items):
            repo, rev, _ = SOURCES[origin[category]]
            record = {
                "pid": f"q{n:03d}",
                "capability": "agentic",
                "category": category,
                "source": f"{repo} @{rev[:12]}",
                "source_id": str(source_id),
                "prompt": prompt,
                "messages": messages,
                "tools": tools,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "seed": SEED,
        "builder": "build_agentic_quirky.py",
        "sources": {
            repo: {"revision": rev, "license": lic}
            for repo, rev, lic in SOURCES.values()
        },
        "files": {
            out.name: {
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "count": len(items),
            }
        },
    }
    (HERE / "MANIFEST_agentic_quirky.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(manifest["files"])


if __name__ == "__main__":
    main()
