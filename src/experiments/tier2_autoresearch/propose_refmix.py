"""Payload mixing G, H and the teammates' reference NLL by base family; sends nothing.

IF evidence per student, each source standardised over the 8 teachers (z):
  Gemma-12B, gpt-oss  z = mean(z(mean of the G/H IF cells it has), z_ref)
  Llama-70B           z_ref (G and H have no rows)
  Gemma-31B           z_G only; the constant if G has no row (ref and H fall
                      below their teacher-shuffle null on the public 31B pair)
  Apertus             the constant (proxy base, untested)
IF cell = 0.30 + 0.15 * z clipped to [0.02, 0.9]; other cells 0.08. The two
public null students and de732cc1 get 0.02. z_ref is the IF mean NLL drop
(mean of ifeval and tuluif): public from dataset_reference_nll/results/
nll_softmax.json (field mean_nll_drop only), private from the extract of the
teammates' private run in outputs/tier2_autoresearch/refnll/private_if.json.

usage: propose_refmix.py --out predictions/proposed_refmix.json [--public-only]
"""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
CAPS = ("reasoning", "math", "IF", "agentic")
Q, R, S, NULL = 0.30, 0.08, 0.15, 0.02
NULLS = ("1332faaf", "f1321ca9", "de732cc1")
APERTUS = ("9bce30de", "7bfc4833", "62760775", "f4d6b90b")
GEMMA31 = ("13b7febb", "7713b7e2", "bf24beec", "f1a05bbd", "379dbc2a",
           "fc7a68f0", "d3b3835d")
LLAMA70 = ("fe289b95", "9a2b75d6", "fb32c437")

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--public-only", action="store_true")
a = ap.parse_args()


def z(x):
    m, sd = mean(x.values()), pstdev(x.values())
    return {t: (v - m) / sd if sd > 0 else 0.0 for t, v in x.items()}


def rows(name):
    d = json.loads((ROOT / "predictions" / f"{name}.json").read_text())
    return d, {k.split("/")[1]: v for k, v in d["students"].items()}


REF_PUBLIC = ROOT / "src/experiments/dataset_reference_nll/results/nll_softmax.json"
pub_ref = json.loads(REF_PUBLIC.read_text())
ref = {
    s: dict(zip(pub_ref["teachers"], v["IF"]["mean_nll_drop"]))
    for s, v in pub_ref["categories"].items()
}
priv = json.loads(
    (ROOT / "outputs/tier2_autoresearch/refnll/private_if.json").read_text()
)
for s, v in priv.items():
    ref[s] = {t: mean(v[ds]["drop"][t] for ds in ("ifeval", "tuluif"))
              for t in v["ifeval"]["drop"]}

g_pub, h_pub = rows("logit_kl_family")[1], rows("llm_dna")[1]
g_file, g_priv = rows("logit_kl_family_private")
h_priv = rows("llm_dna_private")[1]
g = {s: v["IF"] for s, v in g_pub.items()}
g |= {s: g_priv[s]["IF"] for s in g_priv if s[:8] in set(g_file["covered_IF"])}
h = {s: v["IF"] for s, v in (h_pub | h_priv).items()}

req = Request(
    "https://llmgenealogy.com/v1/challenge",
    headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
)
with urlopen(req, timeout=60) as r:
    roster = json.load(r)["students"]

payload, kinds = {}, {}
for sid, v in roster.items():
    if a.public_only and v["split"] != "public":
        continue
    s, ts = sid.split("/")[1], v["teachers"]
    if s[:8] in NULLS:
        payload[sid] = {c: dict.fromkeys(ts, NULL) for c in CAPS}
        continue
    gh = [x for x in (g.get(s), h.get(s)) if x and len(set(x.values())) > 1]
    if s[:8] in APERTUS:
        zz, kind = None, "constant"
    elif s[:8] in GEMMA31:
        g31 = g.get(s)
        ok = g31 and len(set(g31.values())) > 1
        zz, kind = (z(g31), "G") if ok else (None, "constant")
    elif s[:8] in LLAMA70:
        zz, kind = z(ref[s]), "ref"
    else:
        zr = z(ref[s])
        if gh:
            zg = z({t: mean(x[t] for x in gh) for t in ts})
            zz, kind = {t: (zg[t] + zr[t]) / 2 for t in ts}, "ref+GH"
        else:
            zz, kind = zr, "ref"
    kinds[kind] = kinds.get(kind, 0) + 1
    payload[sid] = {c: dict.fromkeys(ts, R) for c in CAPS}
    payload[sid]["IF"] = (
        dict.fromkeys(ts, Q) if zz is None
        else {t: min(0.9, max(NULL, Q + S * zz[t])) for t in ts}
    )

if a.public_only:
    body = {"method": a.out.stem, "students": payload}
else:
    body = payload
a.out.write_text(json.dumps(body, indent=1) + "\n")
print(f"wrote {len(payload)} students to {a.out}; evidence {kinds}")
