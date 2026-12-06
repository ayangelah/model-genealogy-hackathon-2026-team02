"""Full 43-student payload for struct_GH_IF_IF_k1.5; sends nothing.

Public rows come from predictions/struct_GH_IF_IF_k1.5.json. Each private student
with both a G row (covered_IF list) and a non-flat H IF row gets the same transform
(struct.py): IF evidence = mean of the G and H IF cells, per student
0.30 + 1.5 * (x - mean x) clipped to [0.02, 0.9] in IF, 0.08 in every other cell.
Every other student gets the constant (0.30 in IF, 0.08 elsewhere); de732cc1
(weights equal its base) gets 0.02. The constant covers:
- H-only rows: k = 1.5 was tuned on mean(G, H), and H alone at k = 1.5 lost 3.0 and
  1.6 on the public Gemma-31B pair.
- G and H IF rows that disagree (Pearson <= -0.3): the public Gemma-31B pair, where
  H hurt, sits at -0.43 / -0.50; the pairs where the mean helped sit at -0.07 or above.
- Gemma-31B students: H scored below its own teacher-shuffle null on the public 31B
  pair (notes/predictiveness.md), and their private G and H rows disagree.
- The four Apertus students: their G/H rows use a proxy base that no public
  student validates.

usage: propose_struct.py --out predictions/proposed_struct.json
"""

import argparse
import json
from pathlib import Path
from statistics import correlation, mean
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
CAPS = ("reasoning", "math", "IF", "agentic")
Q, R, K, NULL = 0.30, 0.08, 1.5, 0.02
DISAGREE = -0.3
NULL_PRIVATE = "de732cc1b66d4e2388c9749966b3ca4f"
APERTUS = ("9bce30de", "7bfc4833", "62760775", "f4d6b90b")
GEMMA31 = ("13b7febb", "7713b7e2", "bf24beec", "f1a05bbd", "379dbc2a")

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def rows(name):
    d = json.loads((ROOT / "predictions" / f"{name}.json").read_text())
    return d, {k.split("/")[1]: v for k, v in d["students"].items()}


public = rows("struct_GH_IF_IF_k1.5")[1]
g_file, g = rows("logit_kl_family_private")
g_cov = set(g_file["covered_IF"])
h = rows("llm_dna_private")[1]

req = Request(
    "https://llmgenealogy.com/v1/challenge",
    headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
)
with urlopen(req, timeout=60) as r:
    roster = json.load(r)["students"]

payload, used = {}, {}
for sid, v in roster.items():
    s, ts = sid.split("/")[1], v["teachers"]
    if v["split"] == "public":
        payload[sid] = {c: {t: public[s][c][t] for t in ts} for c in CAPS}
        continue
    if s == NULL_PRIVATE:
        payload[sid] = {c: dict.fromkeys(ts, NULL) for c in CAPS}
        continue
    srcs = []
    if (
        s[:8] in g_cov
        and s[:8] not in GEMMA31 + APERTUS
        and s in h
        and len(set(h[s]["IF"].values())) > 1
        and correlation([g[s]["IF"][t] for t in ts], [h[s]["IF"][t] for t in ts])
        > DISAGREE
    ):
        srcs = [g[s]["IF"], h[s]["IF"]]
    used[s[:8]] = len(srcs)
    payload[sid] = {c: dict.fromkeys(ts, R) for c in CAPS}
    if not srcs:
        payload[sid]["IF"] = dict.fromkeys(ts, Q)
        continue
    x = {t: mean(src[t] for src in srcs) for t in ts}
    m = mean(x.values())
    payload[sid]["IF"] = {t: min(0.9, max(NULL, Q + K * (x[t] - m))) for t in ts}

a.out.write_text(json.dumps(payload, indent=1) + "\n")
n = [list(used.values()).count(i) for i in (2, 0)]
print(f"wrote {len(payload)} students; private evidence from G+H {n[0]}, "
      f"constant {n[1]} (+ de732cc1 at 0.02)")
