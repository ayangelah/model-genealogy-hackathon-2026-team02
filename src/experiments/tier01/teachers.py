"""Sample the eight teachers on a prompt file via OpenRouter; resumable.

Same settings as the vector_math pilot corpus (user message only, temperature 0,
max_tokens 2000, reasoning at provider default, reasoning text kept separately), so
the two corpora pool. Stops before the running billed cost passes --budget.

usage: teachers.py --prompts F --out DIR --ledger notes/spend.json --budget USD
       [--limit N] [--only id ...]
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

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
ap.add_argument("--prompts", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--ledger", type=Path, required=True)
ap.add_argument("--budget", type=float, required=True)
ap.add_argument("--limit", type=int)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
prompts = [json.loads(x) for x in a.prompts.read_text().splitlines()]
if a.limit:
    prompts = prompts[: a.limit]
a.out.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
spent = json.loads(a.ledger.read_text())["usd"] if a.ledger.exists() else 0.0
client = httpx.Client(
    timeout=300,
    headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
)


def call(model, prompt):
    body = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=2000,
        usage={"include": True},
    )
    last = None
    for attempt in range(4):
        try:
            r = client.post("https://openrouter.ai/api/v1/chat/completions", json=body)
        except httpx.HTTPError as e:
            last = type(e).__name__
        else:
            if r.status_code not in (429, 500, 502, 503, 504):
                return r.status_code, r.json()
            last = f"http {r.status_code}"
        time.sleep(5 * (attempt + 1))
    return None, {"error": {"message": last}}


def run(teacher):
    global spent
    model = TEACHERS[teacher]
    p = a.out / f"teacher_{teacher}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    good = [r for r in rows if r["http"] == 200 and not r["error"]]
    done = {r["pid"] for r in good}
    if len(good) < len(rows):  # drop failed rows so they are retried
        p.write_text("".join(json.dumps(r) + "\n" for r in good))

    def one(q):
        global spent
        with lock:
            if spent >= a.budget:
                return None
        status, j = call(model, q["prompt"])
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = j.get("usage") or {}
        rec = dict(
            pid=q["pid"],
            label=f"teacher_{teacher}",
            model=model,
            served_model=j.get("model"),
            provider=j.get("provider"),
            http=status,
            error=j.get("error"),
            finish_reason=ch.get("finish_reason"),
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "",
            usage=usage,
        )
        with lock:
            spent += float(usage.get("cost") or 0)
            a.ledger.write_text(json.dumps({"usd": spent}))
            with open(p, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(6) as ex:
        res = [
            r for r in ex.map(one, [q for q in prompts if q["pid"] not in done]) if r
        ]
    bad = sum(1 for r in res if r["error"] or not r["text"].strip())
    print(f"{teacher:9s} {len(res)} new, {bad} empty/error, total ${spent:.3f}")


with ThreadPoolExecutor(8) as pool:
    list(pool.map(run, a.only or TEACHERS))
if spent >= a.budget:
    raise SystemExit("BUDGET REACHED, stopped")
