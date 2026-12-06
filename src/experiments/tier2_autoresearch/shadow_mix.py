"""Add the teammates' category-shadow NNLS weights to refmix for the public 12B pair.

Shadow evidence: IFEval NNLS weights per teacher from
category_shadows/results/attribution.json (only the fit weights are read, no
labels). Only 378bfb1c and d0f25bd6 have shadow fits (no private students yet).
Every other row is copied from predictions/refmix.json.

  --mode shadow  IF z = z(shadow weights)
  --mode mix     IF z = mean(z(shadow), refmix's z), refmix's z recovered from its
                 IF cells as (p - 0.30) / 0.15 (exact where nothing was clipped)

usage: shadow_mix.py --mode mix
"""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[3]
Q, S, NULL = 0.30, 0.15, 0.02
PAIR = ("378bfb1c096146f58c5224584dffc505", "d0f25bd646a345d3823c4b1b238c7103")

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("shadow", "mix"), required=True)
a = ap.parse_args()


def z(x):
    m, sd = mean(x.values()), pstdev(x.values())
    return {t: (v - m) / sd if sd > 0 else 0.0 for t, v in x.items()}


shadow = json.loads(
    (ROOT / "src/experiments/category_shadows/results/attribution.json").read_text()
)["ifeval"]["students"]
base = json.loads((ROOT / "predictions/refmix.json").read_text())["students"]
out = json.loads(json.dumps(base))
for s in PAIR:
    sid = f"henryac/{s}"
    zs = z(shadow[s]["nnls"]["weights"])
    if a.mode == "mix":
        zr = {t: (p - Q) / S for t, p in base[sid]["IF"].items()}
        zs = {t: (zs[t] + zr[t]) / 2 for t in zs}
    out[sid]["IF"] = {t: min(0.9, max(NULL, Q + S * v)) for t, v in zs.items()}
name = f"refmix_shadow_{a.mode}"
(ROOT / "predictions" / f"{name}.json").write_text(
    json.dumps({"method": name, "students": out}, indent=1) + "\n"
)
print(name)
