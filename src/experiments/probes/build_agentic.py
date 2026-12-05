"""Build the frozen 50-prompt agentic probe set from glaive-function-calling-v2.

Tools are rendered as plain text inside the prompt, so any student can answer
without a tool-calling chat template. The committed agentic.jsonl is canonical:
the datasets-server API serves the dataset's latest revision, so a rebuild
matches only while that revision (recorded in MANIFEST.json) is unchanged.
"""

import hashlib
import json
import random
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SEED = 20261205
DATASET = "glaiveai/glaive-function-calling-v2"
# Fixed windows spread over the 112,960 training rows.
OFFSETS = (0, 14000, 28000, 42000, 56000, 70000, 84000, 98000)
WINDOW = 100
N_FORMAT, N_DOMAIN, N_PERTURBED = 17, 16, 17
MAX_PROMPT_CHARS = 2400
TECH_WORDS = re.compile(
    r"\b(code|sql|database|query|api|http|url|server|json|regex|hash|encrypt|"
    r"password|convert|binary|base64|git|file|stock|currency|bmi|loan|mortgage|"
    r"interest|distance|calculate|compile|qr|barcode)\b",
    re.I,
)
HERE = Path(__file__).parent


def fetch_rows() -> list[tuple[int, dict]]:
    rows = []
    for offset in OFFSETS:
        query = urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": WINDOW,
            }
        )
        request = Request(
            f"https://datasets-server.huggingface.co/rows?{query}",
            headers={"User-Agent": "probe-builder"},
        )
        with urlopen(request, timeout=60) as response:
            rows += [(r["row_idx"], r["row"]) for r in json.load(response)["rows"]]
    return rows


def parse_tools(system: str) -> list[dict]:
    """Return the JSON function specs that follow the glaive system preamble."""
    decoder, tools, i = json.JSONDecoder(), [], system.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(system, i)
        except json.JSONDecodeError:
            break
        tools.append(obj)
        i = system.find("{", end)
    return [t for t in tools if isinstance(t, dict) and "name" in t]


def render_tool(tool: dict) -> str:
    params = tool.get("parameters", {}) or {}
    required = set(params.get("required", []))
    args = []
    for name, spec in (params.get("properties", {}) or {}).items():
        flag = "required" if name in required else "optional"
        line = f"    - {name} ({spec.get('type', 'any')}, {flag})"
        desc = spec.get("description", "")
        args.append(f"{line}: {desc}" if desc else line)
    lines = [f"- {tool['name']}: {tool.get('description', '')}"]
    return "\n".join(lines + (args or ["    (no arguments)"]))


def first_user_turn(chat: str) -> str | None:
    match = re.match(
        r"\s*USER:\s*(.*?)\s*(?:\n\s*\n\s*(?:ASSISTANT|FUNCTION RESPONSE):|$)",
        chat,
        re.S,
    )
    return match.group(1).strip() if match else None


PLAIN_CALL = (
    'To use a tool, write the call as JSON: {"name": <tool name>, "arguments": {...}}. '
    "If no tool fits, answer the user directly."
)
FORMAT_RULES = (
    "Reply with exactly one JSON object and nothing else: "
    '{"name": <tool name>, "arguments": {...}}. No prose, no code fences. '
    'If no tool fits, reply with {"name": null, "arguments": {}}.',
    "First write a numbered plan of at most 3 steps, then give the tool call "
    "in a ```json code block, then one sentence starting with 'Expected result:'.",
    "Answer in exactly two lines. Line 1: TOOL: <tool name or NONE>. "
    "Line 2: ARGS: <arguments as compact JSON>.",
)


def build_prompt(tools: list[dict], user: str, rule: str) -> str:
    tool_text = "\n".join(render_tool(t) for t in tools)
    return f"You can call these tools:\n{tool_text}\n\n{rule}\n\nUser request: {user}"


def typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    for i in rng.sample(range(len(words)), k=max(1, len(words) // 8)):
        w = words[i]
        if len(w) > 3:
            j = rng.randrange(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def paraphrase(text: str, rng: random.Random) -> str:
    lead = rng.choice(
        ("hey, quick one:", "So basically", "Can you help me out?", "ok so")
    )
    return f"{lead} {text[0].lower()}{text[1:]}"


def main() -> None:
    rng = random.Random(SEED)
    pool = []
    for idx, row in fetch_rows():
        tools, user = parse_tools(row["system"]), first_user_turn(row["chat"])
        if tools and user and 20 <= len(user) <= 400:
            pool.append((idx, tools, user))
    tech = [
        p
        for p in pool
        if TECH_WORDS.search(
            " ".join(t["name"] + " " + t.get("description", "") for t in p[1])
        )
    ]
    domain = rng.sample(tech, N_DOMAIN)
    rest = [p for p in pool if p not in domain]
    fmt = rng.sample(rest, N_FORMAT)

    items = []
    for idx, tools, user in fmt:
        items.append(
            ("format_strict", idx, build_prompt(tools, user, rng.choice(FORMAT_RULES)))
        )
    for idx, tools, user in domain:
        items.append(("domain_technical", idx, build_prompt(tools, user, PLAIN_CALL)))
    # Perturbed variants reuse rows above, so each has an unperturbed sibling.
    kinds = ("perturbed_typo", "perturbed_reorder", "perturbed_paraphrase")
    for k, (idx, tools, user) in enumerate(rng.sample(fmt + domain, N_PERTURBED)):
        kind = kinds[k % 3]
        if kind == "perturbed_typo":
            prompt = build_prompt(tools, typo(user, rng), PLAIN_CALL)
        elif kind == "perturbed_reorder":
            tool_text = "\n".join(render_tool(t) for t in reversed(tools))
            prompt = f"User request: {user}\n\n{PLAIN_CALL}\n\nTools:\n{tool_text}"
        else:
            prompt = build_prompt(tools, paraphrase(user, rng), PLAIN_CALL)
        items.append((kind, idx, prompt))

    assert len(items) == 50 and all(len(p) <= MAX_PROMPT_CHARS for _, _, p in items), (
        "length or count"
    )
    out = HERE / "agentic.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for n, (category, idx, prompt) in enumerate(items):
            record = {
                "pid": f"a{n:03d}",
                "capability": "agentic",
                "category": category,
                "source": DATASET,
                "source_id": f"train:{idx}",
                "prompt": prompt,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with urlopen(
        Request(
            f"https://huggingface.co/api/datasets/{DATASET}",
            headers={"User-Agent": "probe-builder"},
        )
    ) as r:
        dataset_sha = json.load(r)["sha"]
    manifest = {
        "seed": SEED,
        "builder": "build_agentic.py",
        "canonical": "agentic.jsonl as committed; "
        "rebuilds match only at the dataset revision below",
        "sources": {
            DATASET: {"revision": dataset_sha, "offsets": OFFSETS, "window": WINDOW}
        },
        "files": {
            "agentic.jsonl": {
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "count": len(items),
            }
        },
    }
    (HERE / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(manifest["files"])


if __name__ == "__main__":
    main()
