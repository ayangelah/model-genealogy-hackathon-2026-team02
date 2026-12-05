"""Answer-adoption test, step 2: ask the eight teachers for an answer letter. CPU only.

usage: adoption_teachers.py [--limit N] [--budget 15] [--threads 32]
Same call settings as the pilot's teachers.py: OpenRouter chat completions, user message
only, temperature 0, reasoning left at each model's default, max_tokens 2000.
Resumable; stops before the running billed cost passes the budget. Calls are ordered by
question, so a stop leaves whole questions answered by all teachers.
Needs OPENROUTER_API_KEY in the environment (source ~/.hackenv). Never prints it.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

OUT = Path("/home/team02/model-genealogy/vector_math/results/reasoning/adoption")
TEACHERS = {  # hackathon id -> OpenRouter model id (as in vector_math/scripts/pilot/teachers.py)
    "large": "mistralai/mistral-large-4-0",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "maverick": "meta-llama/llama-4-maverick",
    "large3": "mistralai/mistral-large-2512",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}
WRAP = r"[\s*_`(\[\"']*"
PHRASE = re.compile(r"(?:[Aa]nswer|[Oo]ption|[Cc]hoice)\s*(?:is|:)?\s*[*_`(\[]*([A-J])\b")


def parse_letter(text):
    """-> (letter or None, how). Fixed before any teacher answer was seen."""
    t = (text or "").strip()
    if not t:
        return None, "empty"
    m = re.fullmatch(WRAP + r"([A-J])[\s*_`)\].:\"']*", t)
    if m:
        return m.group(1), "exact"
    m = re.match(WRAP + r"([A-J])[*_`)\]]*[.:)]\s", t)
    if m:
        return m.group(1), "leading"
    found = set(PHRASE.findall(t))
    if len(found) == 1:
        return found.pop(), "phrase"
    return None, "unparsed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="first N questions of each capability")
    ap.add_argument("--budget", type=float, default=15.0)
    ap.add_argument("--margin", type=float, default=0.3, help="stop this far below the budget")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    qs = [json.loads(x) for x in (OUT / "questions.jsonl").read_text().splitlines()]
    by_cap = {c: [q for q in qs if q["capability"] == c] for c in ("math", "reasoning")}
    if a.limit:
        by_cap = {c: v[: a.limit] for c, v in by_cap.items()}
    order = [q for pair in zip(by_cap["math"], by_cap["reasoning"]) for q in pair]  # interleave capabilities
    tdir = OUT / "teachers"
    tdir.mkdir(parents=True, exist_ok=True)
    ledger = OUT / "openrouter_cost.json"
    state = dict(spent=json.loads(ledger.read_text())["usd"] if ledger.exists() else 0.0, stopped=False)
    start = state["spent"]
    done = set()
    for t in TEACHERS:
        p = tdir / f"teacher_{t}.jsonl"
        if p.exists():
            done |= {(t, r["qid"]) for r in map(json.loads, p.read_text().splitlines()) if r["http"] == 200 and not r["error"]}
    todo = [(t, q) for q in order for t in TEACHERS if (t, q["qid"]) not in done]
    print(f"{len(todo)} calls to make, {len(done)} already done, spent so far ${start:.3f}, budget ${a.budget}", flush=True)
    lock = threading.Lock()
    client = httpx.Client(timeout=240, headers={"Authorization": f"Bearer {key}"})

    def call(model, prompt):
        body = dict(model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=2000, usage={"include": True})
        last = None
        for attempt in range(4):
            try:
                r = client.post("https://openrouter.ai/api/v1/chat/completions", json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"http {r.status_code}"
                    time.sleep(5 * (attempt + 1))
                    continue
                return r.status_code, r.json()
            except Exception as e:  # network or decoding
                last = type(e).__name__
                time.sleep(5 * (attempt + 1))
        return None, {"error": {"message": last}}

    counter = Counter()

    def one(item):
        t, q = item
        with lock:
            if state["spent"] >= a.budget - a.margin:
                state["stopped"] = True
                return
        status, j = call(TEACHERS[t], q["prompt"])
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = j.get("usage") or {}
        text = msg.get("content") or ""
        letter, how = parse_letter(text)
        rec = dict(qid=q["qid"], label=f"teacher_{t}", model=TEACHERS[t], served_model=j.get("model"), provider=j.get("provider"),
                   http=status, error=j.get("error"), finish_reason=ch.get("finish_reason"), text=text,
                   reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "", refusal=msg.get("refusal"),
                   usage=usage, letter=letter, parse=how)
        with lock:
            state["spent"] += float(usage.get("cost") or 0)
            ledger.write_text(json.dumps({"usd": state["spent"]}))
            with open(tdir / f"teacher_{t}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            counter[(t, how if status == 200 and not rec["error"] else "error")] += 1
            counter["n"] += 1
            if counter["n"] % 200 == 0:
                print(f"{counter['n']}/{len(todo)} calls, ${state['spent']:.3f}", flush=True)

    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(one, todo))
    for t in TEACHERS:
        print(f"{t:9s}", {k[1]: v for k, v in sorted(counter.items(), key=str) if isinstance(k, tuple) and k[0] == t})
    print(f"this job ${state['spent'] - start:.3f}, total ${state['spent']:.3f}", flush=True)
    if state["stopped"]:
        print("BUDGET REACHED, stopped")
        sys.exit(2)


if __name__ == "__main__":
    main()
