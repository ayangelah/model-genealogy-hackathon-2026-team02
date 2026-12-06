"""Blind battery on the teammates' dataset reference NLL (notes/refnll_blind.md).

Reads only categories[student][cap]["mean_nll_drop"] from
dataset_reference_nll/results/nll_softmax.json; that file also holds answer-key
targets, which are never read. Writes public-only payloads to predictions/.

  refnll.py build --caps IF --s 0.1                 evidence of IF in IF
  refnll.py build --caps reasoning,math,IF,agentic  each capability in its own cell
  refnll.py build --pool                            mean z over capabilities, in IF
  refnll.py build --gh --s 0.1                      z = mean(z_GH, z_ref) in IF
  refnll.py build ... --shuffle SEED | --prior      shuffle null / teacher-average prior
  refnll.py build ... --resid                       minus teacher average (exploratory)
  refnll.py agree                                   Spearman of ref IF vs G and H IF
"""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[3]
CAPS = ("reasoning", "math", "IF", "agentic")
Q, R, NULL = 0.30, 0.08, 0.02
NULLS = ("1332faaf", "f1321ca9")
SRC = ROOT / "src/experiments/dataset_reference_nll/results/nll_softmax.json"


def load_ref():
    d = json.loads(SRC.read_text())
    teachers = d["teachers"]
    return teachers, {
        s: {c: dict(zip(teachers, v[c]["mean_nll_drop"])) for c in CAPS}
        for s, v in d["categories"].items()
    }


def z(x):
    m, sd = mean(x.values()), pstdev(x.values())
    return {t: (v - m) / sd if sd > 0 else 0.0 for t, v in x.items()}


def gh_if():
    rows = [
        {k.split("/")[1]: v for k, v in json.loads(
            (ROOT / "predictions" / f"{n}.json").read_text())["students"].items()}
        for n in ("logit_kl_family", "llm_dna")
    ]
    return {s: {t: mean(r[s]["IF"][t] for r in rows) for t in rows[0][s]["IF"]}
            for s in rows[0]}


def build(a):
    teachers, ref = load_ref()
    trained = sorted(s for s in ref if s[:8] not in NULLS)
    ev = {}  # student -> {cap: {teacher: z}}
    for s in trained:
        if a.pool:
            zs = [z(ref[s][c]) for c in CAPS]
            ev[s] = {"IF": {t: mean(zc[t] for zc in zs) for t in teachers}}
        elif a.gh:
            g = gh_if().get(s)
            zr = z(ref[s]["IF"])
            flat = g is None or len(set(g.values())) == 1
            ev[s] = {"IF": zr if flat else {t: (z(g)[t] + zr[t]) / 2 for t in teachers}}
        else:
            ev[s] = {c: z(ref[s][c]) for c in a.caps.split(",")}
    if a.resid:
        avg = {c: {t: mean(ev[s][c][t] for s in trained) for t in teachers}
               for c in ev[trained[0]]}
        ev = {
            s: {c: z({t: v[t] - avg[c][t] for t in teachers}) for c, v in ev[s].items()}
            for s in trained
        }
    if a.prior:
        avg = {c: {t: mean(ev[s][c][t] for s in trained) for t in teachers}
               for c in ev[trained[0]]}
        ev = {s: avg for s in trained}
    if a.shuffle is not None:
        rng = random.Random(a.shuffle)
        for s in trained:
            perm = teachers[:]
            rng.shuffle(perm)
            ev[s] = {c: {perm[i]: v[t] for i, t in enumerate(teachers)}
                     for c, v in ev[s].items()}
    out = {}
    for s in ref:
        if s[:8] in NULLS:
            out[s] = {c: dict.fromkeys(teachers, NULL) for c in CAPS}
            continue
        out[s] = {c: dict.fromkeys(teachers, R) for c in CAPS}
        for c, v in ev[s].items():
            out[s][c] = {t: min(0.9, max(NULL, Q + a.s * v[t])) for t in teachers}
    return out


def agree():
    teachers, ref = load_ref()
    rows = {n: {k.split("/")[1]: v for k, v in json.loads(
        (ROOT / "predictions" / f"{f}.json").read_text())["students"].items()}
        for n, f in (("G", "logit_kl_family"), ("H", "llm_dna"))}

    def rank(x):
        order = sorted(x, key=x.get)
        return {t: order.index(t) for t in x}

    def spearman(x, y):
        rx, ry = rank(x), rank(y)
        mx, my = mean(rx.values()), mean(ry.values())
        num = sum((rx[t] - mx) * (ry[t] - my) for t in x)
        sx = sum((rx[t] - mx) ** 2 for t in x)
        den = (sx * sum((ry[t] - my) ** 2 for t in x)) ** 0.5
        return num / den if den else float("nan")

    for s in sorted(ref):
        if s[:8] in NULLS:
            continue
        cells = [f"{n} {spearman(ref[s]['IF'], rows[n][s]['IF']):+.2f}"
                 if len(set(rows[n][s]["IF"].values())) > 1 else f"{n} flat"
                 for n in rows]
        top = max(ref[s]["IF"], key=ref[s]["IF"].get)
        print(s[:8], *cells, "ref top IF:", top)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--caps", default="IF")
    b.add_argument("--s", type=float, default=0.10)
    b.add_argument("--pool", action="store_true")
    b.add_argument("--gh", action="store_true")
    b.add_argument("--prior", action="store_true")
    b.add_argument("--resid", action="store_true")
    b.add_argument("--shuffle", type=int)
    b.add_argument("--name", required=True)
    b.add_argument("--outdir", default="predictions")
    sub.add_parser("agree")
    a = ap.parse_args()
    if a.cmd == "agree":
        agree()
        return
    path = ROOT / a.outdir / f"{a.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build(a)
    path.write_text(json.dumps(
        {"method": a.name, "settings": {k: v for k, v in vars(a).items() if k != "cmd"},
         "students": {f"henryac/{s}": v for s, v in rows.items()}}, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
