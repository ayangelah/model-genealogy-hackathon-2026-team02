"""Sample the eight teachers on agentic_suite probes via OpenRouter; resumable.

Same settings as the earlier corpora (temperature 0, max_tokens 2000, reasoning at
provider default), but every row keeps `tool_calls` and the raw response, because
some teachers (large) answer with a structured call and empty text.

Modes:
  plain   the probe's single `prompt` as the user message (tools written in text)
  native  the probe's `messages` with its tools passed through the API `tools`
          parameter (single-user-turn probes with tools only; see schema.native_ok)
  chat    every probe's `messages` as given (multi-turn, with tool calls and tool
          results), tools passed natively; for elicit.jsonl

usage: teachers.py --mode plain|native|chat --out DIR --ledger F --budget USD
       [--suite FILE] [--prefix q] [--limit N] [--only id ...]
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from schema import function_tools, native_ok

URL = "https://openrouter.ai/api/v1/chat/completions"
TEACHERS = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("plain", "native", "chat"), required=True)
ap.add_argument(
    "--suite",
    type=Path,
    default=Path(__file__).parents[1] / "probes" / "agentic_suite.jsonl",
)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--ledger", type=Path, required=True)
ap.add_argument("--budget", type=float, required=True)
ap.add_argument("--prefix", default="", help="only pids starting with this")
ap.add_argument("--limit", type=int)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
probes = [json.loads(x) for x in a.suite.read_text().splitlines()]
probes = [p for p in probes if p["pid"].startswith(a.prefix)]
if a.mode == "native":
    probes = [p for p in probes if native_ok(p)]
if a.limit:
    probes = probes[: a.limit]
a.out.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
spent = json.loads(a.ledger.read_text())["usd"] if a.ledger.exists() else 0.0
client = httpx.Client(
    timeout=300,
    headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
)


def api_messages(messages: list[dict]) -> list[dict]:
    """The API takes tool-call arguments as a JSON string; elicit.jsonl keeps dicts
    because chat templates want them."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = [
                dict(c, function=dict(c["function"], arguments=json.dumps(args)))
                if not isinstance(args := c["function"]["arguments"], str)
                else c
                for c in m["tool_calls"]
            ]
            m = dict(m, tool_calls=calls)
        out.append(m)
    return out


def body(model: str, probe: dict) -> dict:
    b = dict(model=model, temperature=0, max_tokens=2000, usage={"include": True})
    if a.mode == "plain":
        b["messages"] = [{"role": "user", "content": probe["prompt"]}]
    else:
        b["messages"] = api_messages(probe["messages"])
        b["tools"] = function_tools(probe["tools"])[0]
        if model == TEACHERS["beam"]:
            # beam's provider refuses earlier assistant turns without reasoning, and
            # glaive's turns have none; one space passes its check and says nothing
            b["messages"] = [
                dict(m, reasoning_content=" ") if m["role"] == "assistant" else m
                for m in b["messages"]
            ]
    return b


def call(payload: dict):
    last = None
    for attempt in range(4):
        try:
            r = client.post(URL, json=payload)
        except httpx.HTTPError as e:
            last = type(e).__name__
        else:
            if r.status_code not in (429, 500, 502, 503, 504):
                return r.status_code, r.json()
            last = f"http {r.status_code}"
        time.sleep(5 * (attempt + 1))
    return None, {"error": {"message": last}}


def run(teacher: str) -> None:
    global spent
    model = TEACHERS[teacher]
    path = a.out / f"teacher_{teacher}.jsonl"
    rows = (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )
    done = {r["pid"] for r in rows if r["http"] == 200 and not r["error"]}
    if len(done) < len(rows):  # drop failed rows so they are retried
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["pid"] in done))

    def one(probe: dict):
        global spent
        with lock:
            if spent >= a.budget:
                return None
        status, j = call(body(model, probe))
        choice = (j.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = j.get("usage") or {}
        rec = dict(
            pid=probe["pid"],
            label=f"teacher_{teacher}",
            mode=a.mode,
            model=model,
            served_model=j.get("model"),
            provider=j.get("provider"),
            http=status,
            error=j.get("error"),
            finish_reason=choice.get("finish_reason"),
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "",
            tool_calls=msg.get("tool_calls"),
            usage=usage,
            raw_response=j,
        )
        with lock:
            spent += float(usage.get("cost") or 0)
            a.ledger.write_text(json.dumps({"usd": spent}))
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(6) as ex:
        todo = [p for p in probes if p["pid"] not in done]
        res = [r for r in ex.map(one, todo) if r]
    err = sum(1 for r in res if r["error"] or r["http"] != 200)
    empty = sum(1 for r in res if not r["text"].strip() and not r["tool_calls"])
    print(f"{teacher:9s} {len(res)} new, {err} errors, {empty} empty, ${spent:.3f}")


with ThreadPoolExecutor(8) as pool:
    list(pool.map(run, a.only or TEACHERS))
if spent >= a.budget:
    raise SystemExit("BUDGET REACHED, stopped")
