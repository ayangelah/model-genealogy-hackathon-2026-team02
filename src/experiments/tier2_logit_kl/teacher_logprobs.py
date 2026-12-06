"""Teacher responses with per-token top-k logprobs via OpenRouter; resumable.

Same prompt format as tier01/teachers.py (user message only, temperature 0), plus
logprobs=true, top_logprobs=K and provider.require_parameters so OpenRouter only
routes to providers that honour logprobs. Records billed usage in a ledger and stops
before --budget.

usage: teacher_logprobs.py --prompts F [F ...] --out DIR --ledger F --budget USD
       [--k 20] [--max-tokens 300] [--only teacher ...] [--pids F]
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import TEACHERS as NAMES  # noqa: E402

MODELS = {
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
assert set(MODELS) == set(NAMES)

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", type=Path, nargs="+", required=True)
ap.add_argument("--pids", type=Path, help="JSON list of pids to keep")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--ledger", type=Path, required=True)
ap.add_argument("--budget", type=float, required=True)
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--max-tokens", type=int, default=300)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
prompts = [json.loads(x) for p in a.prompts for x in p.read_text().splitlines()]
if a.pids:
    keep = set(json.loads(a.pids.read_text()))
    prompts = [q for q in prompts if q["pid"] in keep]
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
        max_tokens=a.max_tokens,
        logprobs=True,
        top_logprobs=a.k,
        provider={"require_parameters": True},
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
    p = a.out / f"teacher_{teacher}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    done = {r["pid"] for r in rows if r["http"] == 200 and not r["error"]}
    if len(done) < len(rows):  # drop failed rows so they are retried
        p.write_text("".join(json.dumps(r) + "\n" for r in rows if r["pid"] in done))

    def one(q):
        global spent
        with lock:
            if spent >= a.budget:
                return None
        status, j = call(MODELS[teacher], q["prompt"])
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        lp = (ch.get("logprobs") or {}).get("content") or []
        usage = j.get("usage") or {}
        rec = dict(
            pid=q["pid"],
            capability=q.get("capability"),
            teacher=teacher,
            provider=j.get("provider"),
            http=status,
            error=j.get("error"),
            finish_reason=ch.get("finish_reason"),
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning") or "",
            logprobs=[
                dict(
                    token=t.get("token"),
                    logprob=t.get("logprob"),
                    top=[
                        [u.get("token"), u.get("logprob")]
                        for u in t.get("top_logprobs") or []
                    ],
                )
                for t in lp
            ],
            usage=usage,
        )
        with lock:
            spent += float(usage.get("cost") or 0)
            a.ledger.write_text(json.dumps({"usd": spent}))
            with open(p, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(16) as ex:
        res = [
            r for r in ex.map(one, [q for q in prompts if q["pid"] not in done]) if r
        ]
    ok = [r for r in res if r["logprobs"]]
    k = max((len(t["top"]) for r in ok for t in r["logprobs"]), default=0)
    errs = {str((r["error"] or {}).get("message"))[:80] for r in res if r["error"]}
    print(
        f"{teacher:9s} {len(res)} new, {len(ok)} with logprobs (max k {k}), "
        f"total ${spent:.3f} {errs or ''}",
        flush=True,
    )


with ThreadPoolExecutor(8) as pool:
    list(pool.map(run, a.only or MODELS))
if spent >= a.budget:
    raise SystemExit("BUDGET REACHED, stopped")
