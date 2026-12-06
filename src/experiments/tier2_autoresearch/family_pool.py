"""struct_GH_IF_IF_k1.5 with each student's IF evidence shrunk toward its base family.

Evidence x per student is the same as in propose_struct.py (public: mean of G and
H IF cells; private: the sources propose_struct.py allows). Before the per-student
calibration 0.30 + 1.5 * (x - mean x), x becomes (1 - lam) * x + lam * f, where f
is the mean x over every student of the same base family that has evidence
(public and private together). Uses method outputs only, no labels.

Writes predictions/famlam<lam>.json (public rows only, for a dry run) and, with
--full, predictions/proposed_famlam<lam>.json (all 43 students).

usage: family_pool.py --lam 0.5 [--full]
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
CAPS = ("reasoning", "math", "IF", "agentic")
Q, R, K, NULL = 0.30, 0.08, 1.5, 0.02
NULL_PRIVATE = "de732cc1b66d4e2388c9749966b3ca4f"
APERTUS = ("9bce30de", "7bfc4833", "62760775", "f4d6b90b")
GEMMA31 = ("13b7febb", "7713b7e2", "bf24beec", "f1a05bbd", "379dbc2a")
FAMILY = {
    "gemma31": GEMMA31 + ("fc7a68f0", "d3b3835d"),
    "gptoss": ("397bf05a", "5ea7dcfd", "9e85d3ec", "d1372712", "4664657d"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, required=True)
ap.add_argument("--full", action="store_true")
a = ap.parse_args()


def rows(name):
    d = json.loads((ROOT / "predictions" / f"{name}.json").read_text())
    return d, {k.split("/")[1]: v for k, v in d["students"].items()}


def family(s):
    # everything not listed is Gemma-12B among students that carry evidence
    return next((f for f, ids in FAMILY.items() if s[:8] in ids), "gemma12")


base = rows("struct_GH_IF_IF_k1.5")[1]
g_pub, h_pub = rows("logit_kl_family")[1], rows("llm_dna")[1]
g_file, g_priv = rows("logit_kl_family_private")
g_cov = set(g_file["covered_IF"])
h_priv = rows("llm_dna_private")[1]
req = Request(
    "https://llmgenealogy.com/v1/challenge",
    headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
)
with urlopen(req, timeout=60) as r:
    roster = json.load(r)["students"]
TEACHERS = next(iter(roster.values()))["teachers"]

# evidence per student, keyed by bare id; public students reuse struct's choice:
# a row struct gave the constant or the null gate (flat IF) has no evidence
evidence = {}
for sid, v in roster.items():
    s = sid.split("/")[1]
    if v["split"] == "public":
        if len(set(base[s]["IF"].values())) > 1:
            evidence[s] = {
                t: mean((g_pub[s]["IF"][t], h_pub[s]["IF"][t])) for t in TEACHERS
            }
        continue
    if s == NULL_PRIVATE or s[:8] in APERTUS:
        continue
    srcs = [g_priv[s]["IF"]] if s[:8] in g_cov else []
    if s[:8] not in GEMMA31 and s in h_priv and len(set(h_priv[s]["IF"].values())) > 1:
        srcs.append(h_priv[s]["IF"])
    if srcs:
        evidence[s] = {t: mean(src[t] for src in srcs) for t in TEACHERS}

fam_mean = {
    f: {
        t: mean(x[t] for s, x in evidence.items() if family(s) == f)
        for t in TEACHERS
    }
    for f in ("gemma12", "gemma31", "gptoss")
}

payload = {}
for sid, v in roster.items():
    s = sid.split("/")[1]
    if v["split"] == "private" and not a.full:
        continue
    if s not in evidence:
        payload[sid] = (
            base[s]
            if v["split"] == "public"
            else {
                c: dict.fromkeys(
                    TEACHERS,
                    NULL if s == NULL_PRIVATE else (Q if c == "IF" else R),
                )
                for c in CAPS
            }
        )
        continue
    f = fam_mean[family(s)]
    x = {t: (1 - a.lam) * evidence[s][t] + a.lam * f[t] for t in TEACHERS}
    m = mean(x.values())
    payload[sid] = {c: dict.fromkeys(TEACHERS, R) for c in CAPS}
    payload[sid]["IF"] = {t: min(0.9, max(NULL, Q + K * (x[t] - m))) for t in TEACHERS}

name = f"famlam{a.lam:g}"
pub = {k: v for k, v in payload.items() if roster[k]["split"] == "public"}
(ROOT / "predictions" / f"{name}.json").write_text(
    json.dumps({"method": name, "students": pub}, indent=1) + "\n"
)
if a.full:
    (ROOT / "predictions" / f"proposed_{name}.json").write_text(
        json.dumps(payload, indent=1) + "\n"
    )
print(name, len(payload), "students;", len(evidence), "with evidence")
