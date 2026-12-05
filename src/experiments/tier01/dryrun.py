"""Dry-run one method's predictions, or a weighted average of several, on public.

predictions/<method>.json: {"method": str, "students": {student_id: {capability:
{teacher: probability}}}, "tokens": {student_id: {capability: {teacher: {"mean": M,
"variance": V}}}}} ("tokens" optional; a token forecast replaces that cell's
probability). Every run uses every public student in the live manifest; a student
or cell a method leaves out is sent as omitted (scored as 0). There is no official
option: the URL always carries dry_run=true.

usage: dryrun.py predictions/a.json [predictions/b.json ...] [--weights 2 1]
       [--name ensemble] [--no-tokens]
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
BASE = "https://llmgenealogy.com"
CAPS = ("reasoning", "math", "IF", "agentic")


def get(url, body=None):
    headers = {"User-Agent": "ModelGenealogyStarter/0.1.0"}
    if body is not None:
        headers |= {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['TEAM_API_KEY']}",
        }
    for _ in range(3):
        req = Request(url, data=body, headers=headers)
        try:
            with urlopen(req, timeout=60) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code != 429:
                raise SystemExit(f"HTTP {e.code}: {e.read()[:300]!r}") from None
            wait = int(e.headers.get("Retry-After") or 60)
            print(f"429, waiting Retry-After={wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("still rate limited after 3 attempts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--name")
    ap.add_argument("--no-tokens", action="store_true")
    ap.add_argument(
        "--propose",
        type=Path,
        help="write the full proposed payload here (private students get "
        "--private-prior in every cell) and send nothing",
    )
    ap.add_argument("--private-prior", type=float, default=0.22)
    a = ap.parse_args()
    weights = a.weights or [1.0] * len(a.files)
    preds = [json.loads(f.read_text()) for f in a.files]
    name = a.name or "+".join(p["method"] for p in preds)
    roster = get(f"{BASE}/v1/challenge")["students"]
    public = sorted(s for s, v in roster.items() if v["split"] == "public")
    payload = {}
    for s in public:
        cells = {}
        for cap in CAPS:
            for t in {t for p in preds for t in p["students"].get(s, {}).get(cap, {})}:
                v = sum(
                    w * p["students"].get(s, {}).get(cap, {}).get(t, 0.0)
                    for p, w in zip(preds, weights)
                ) / sum(weights)
                cells.setdefault(cap, {})[t] = min(1.0, max(0.0, v))
        if len(preds) == 1 and not a.no_tokens:
            for cap, ts in preds[0].get("tokens", {}).get(s, {}).items():
                cells.setdefault(cap, {}).update(ts)
        payload[s] = cells
    if a.propose:
        for s, v in sorted(roster.items()):
            if v["split"] == "private":
                payload[s] = {
                    c: dict.fromkeys(v["teachers"], a.private_prior) for c in CAPS
                }
        a.propose.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"wrote {len(payload)} students to {a.propose}; nothing sent")
        return
    body = json.dumps(payload, allow_nan=False).encode()
    res = get(f"{BASE}/v1/submissions?dry_run=true", body)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    out = ROOT / "outputs" / "tier01" / "dryruns"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stamp.replace(' ', '_')}_{name}.json").write_text(
        json.dumps({"payload": payload, "result": res}, indent=1)
    )
    per = res["public_student_scores"]
    print(f"{name}: public_score={res['public_score']:.4f}")
    for s in public:
        print(f"  {s[-32:-24]} {per.get(s)}")
    with open(ROOT / "notes" / "results.md", "a") as f:
        f.write(
            f"| {stamp} | {name} | {weights if len(preds) > 1 else ''} "
            f"| {res['public_score']:.4f} | {len(public)} public |\n"
        )


if __name__ == "__main__":
    main()
