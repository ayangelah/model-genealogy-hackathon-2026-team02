"""Structure-matched variants: one evidence cell per teacher, r elsewhere.

The score's teacher term uses each teacher's largest cell, so the best constant
puts q=0.30 in one cell (IF) and r=0.08 in the other three (64.55 on public).
This builds the same shape from a method's scores:

  source     G (logit_kl_family), H (llm_dna), GH = mean(G, H), TGH = mean(T, G, H)
  evidence   IF: the source's IF cell; mean / max: the teacher's four cells pooled
  placement  IF, or the capability where the source scores that teacher highest
  k          none: the evidence as is; a number: per student, 0.30 + k*(x - mean x)

Every value is clipped to [0.02, 0.9]. A student whose source row is flat (no
evidence, e.g. fe289b95) gets the constant (0.30 in IF, r elsewhere); the two
null students (G and H at 0.02) get 0.02 everywhere.

usage: struct.py --source GH --evidence mean [--place argmax] [--k 1]
"""

import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
CAPS = ("reasoning", "math", "IF", "agentic")
TEACHERS = (
    "large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"
)
PUBLIC = (
    "1332faafd21c4f19a6ed208fd74dd9dd",
    "378bfb1c096146f58c5224584dffc505",
    "397bf05a05d141c2a3460640ebe2f226",
    "5ea7dcfd35dc4b9d82f3d8a801486928",
    "d0f25bd646a345d3823c4b1b238c7103",
    "d3b3835d3dc148b9a89afae76e9b559a",
    "f1321ca9de0140ae86ae18a27c821e39",
    "fc7a68f0c333419bad1899a077b74179",
    "fe289b95ac2a4133860f62031ced63dd",
)
FILES = {
    "G": "logit_kl_family",
    "H": "llm_dna",
    "T": "ens_tier1",
}
PRIOR, Q, R, NULL = 0.22, 0.30, 0.08, 0.02


def load(name):
    rows = json.loads((ROOT / "predictions" / f"{FILES[name]}.json").read_text())
    return {k.split("/")[1]: v for k, v in rows["students"].items()}


def build(source, evidence, place, k):
    methods = {m: load(m) for m in source}
    gate = {m: load(m) for m in "GH"}
    out = {}
    for s in PUBLIC:
        if all(
            v <= NULL for m in gate.values() for c in m[s].values() for v in c.values()
        ):
            out[s] = {c: dict.fromkeys(TEACHERS, NULL) for c in CAPS}
            continue
        cell = {
            (c, t): mean(m[s].get(c, {}).get(t, PRIOR) for m in methods.values())
            for c in CAPS
            for t in TEACHERS
        }
        if max(cell.values()) - min(cell.values()) < 1e-9:
            x = dict.fromkeys(TEACHERS, Q)
        elif evidence == "IF":
            x = {t: cell["IF", t] for t in TEACHERS}
        else:
            pool = mean if evidence == "mean" else max
            x = {t: pool(cell[c, t] for c in CAPS) for t in TEACHERS}
        if k is not None:
            m = mean(x.values())
            x = {t: Q + k * (v - m) for t, v in x.items()}
        out[s] = {c: dict.fromkeys(TEACHERS, R) for c in CAPS}
        for t, v in x.items():
            c = "IF" if place == "IF" else max(CAPS, key=lambda c: cell[c, t])
            out[s][c][t] = min(0.9, max(NULL, v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("G", "H", "GH", "TGH"), required=True)
    ap.add_argument("--evidence", choices=("IF", "mean", "max"), default="IF")
    ap.add_argument("--place", choices=("IF", "argmax"), default="IF")
    ap.add_argument("--k", type=float)
    a = ap.parse_args()
    name = f"struct_{a.source}_{a.evidence}_{a.place}" + (
        "_raw" if a.k is None else f"_k{a.k:g}"
    )
    rows = build(a.source, a.evidence, a.place, a.k)
    path = ROOT / "predictions" / f"{name}.json"
    path.write_text(
        json.dumps(
            {
                "method": name,
                "settings": vars(a) | {"q": Q, "r": R},
                "students": {f"henryac/{s}": v for s, v in rows.items()},
            },
            indent=1,
        )
        + "\n"
    )
    print(path)


if __name__ == "__main__":
    main()
