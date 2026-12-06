"""Per-text divergences between teacher top-k logprobs and each model's top-k (CPU).

usage: features.py --teachers DIR --out stats.jsonl LABEL=TASK_OUTPUT_DIR ...

Teacher tokens (OpenRouter top-20, decoded strings) and model tokens (score_topk.py
top-50 ids, decoded with the model's tokenizer) are aligned by character offset in
the answer text: a position counts when a teacher token and a model token start at
the same character, so both predict the continuation from the same text prefix.
Per (model, teacher, pid) it writes the means over aligned positions of
  ce:     -sum_s pT(s) log qM(s), teacher top-20 renormalised, qM matched by exact
          decoded string (floor 1e-5 when the string is not in the model's top-50);
  ce_unc: ce at positions where the teacher's top-1 probability is below 0.9;
  uld:    L1 distance between sorted, renormalised top-20 probability vectors (ULD,
          no vocab map);
and nll (mean -log p of the actual answer tokens, all positions; every teacher,
including those without teacher logprobs).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

FLOOR = math.log(1e-5)
ap = argparse.ArgumentParser()
ap.add_argument("--teachers", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("models", nargs="+")
a = ap.parse_args()


def teacher_positions(r):
    """char start in r["text"] -> (top-20 probs renormalised, strings)."""
    toks = [t["token"] or "" for t in r["logprobs"]]
    s, text = "".join(toks), r["text"]
    if text in s:
        base = s.index(text)
    else:
        o = text.find(s[:40]) if len(s) >= 10 else -1
        if o < 0:
            return {}
        base = -o
    pos, c = {}, -base
    for tok, t in zip(toks, r["logprobs"]):
        if 0 <= c < len(text) and t["top"]:
            p = np.exp([x[1] for x in t["top"]])
            pos[c] = (p / p.sum(), [x[0] for x in t["top"]])
        c += len(tok)
    return pos


tpos = {}
for f in sorted(a.teachers.glob("teacher_*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["text"].strip() and r["logprobs"]:
            tpos[(r["teacher"], r["pid"])] = (r["text"], teacher_positions(r))

with open(a.out, "w") as fo:
    for spec in a.models:
        label, d = spec.split("=")
        d = Path(d)
        idx = json.loads((d / f"{label}.index.json").read_text())
        z = np.load(d / f"{label}.npz")
        ids, lp, logp = z["ids"], z["lp"].astype(np.float32), z["logp"]
        tok = AutoTokenizer.from_pretrained(idx["repo"], revision=idx["revision"])
        uniq = np.unique(ids)
        dec = dict(zip(uniq.tolist(), tok.batch_decode([[i] for i in uniq.tolist()])))
        for it in idx["items"]:
            n, st = it["n"], it["start"]
            rec = dict(
                label=label,
                teacher=it["teacher"],
                pid=it["pid"],
                source=it["source"],
                n=n,
                nll=float(-logp[st : st + n].mean()) if n else None,
            )
            tp = tpos.get((it["teacher"], it["pid"]))
            if tp and it["source"] == "logprobs":
                text, pos = tp
                shift = text.index(it["body"]) if it["body"] in text else 0
                ce, ce_unc, uld = [], [], []
                for j in range(n):
                    c = it["off"][j][0] + shift
                    if c not in pos:
                        continue
                    pt, st_ = pos[c]
                    row = st + j
                    q = {}
                    for i, v in zip(ids[row], lp[row]):
                        s = dec[int(i)]
                        q[s] = np.logaddexp(q[s], v) if s in q else v
                    x = -sum(p * q.get(s, FLOOR) for p, s in zip(pt, st_))
                    ce.append(x)
                    if pt.max() < 0.9:
                        ce_unc.append(x)
                    qs = np.exp(lp[row][: len(pt)].astype(float))
                    qs /= qs.sum()
                    uld.append(float(np.abs(np.sort(pt)[::-1] - qs).sum()))
                rec |= dict(
                    n_aligned=len(ce),
                    ce=float(np.mean(ce)) if ce else None,
                    n_unc=len(ce_unc),
                    ce_unc=float(np.mean(ce_unc)) if ce_unc else None,
                    uld=float(np.mean(uld)) if uld else None,
                )
            fo.write(json.dumps(rec) + "\n")
        print(label, len(idx["items"]), "texts", flush=True)
