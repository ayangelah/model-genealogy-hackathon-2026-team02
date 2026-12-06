"""Leave-one-student-out estimate for the struct_* variants, from dry-run receipts.

For each held-out trained student, pick the variant (baseline included) with the
best mean per-student score on the other trained students, then report its score
on the held-out student against the baseline's. --pairs holds out the two twin
pairs (identical baseline scores, near-identical method rows) together.

usage: struct_loso.py [--pairs]
"""

import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
BASELINE = "const_IF0.3_r0.08"
TRAINED = ("378bfb1c", "d0f25bd6", "397bf05a", "5ea7dcfd", "fc7a68f0", "d3b3835d",
           "fe289b95")
TWINS = (("378bfb1c", "d0f25bd6"), ("397bf05a", "5ea7dcfd"))

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", action="store_true")
a = ap.parse_args()

scores = {}
for p in sorted((ROOT / "outputs/tier01/dryruns").glob("*.json")):
    name = p.stem.split("_UTC_", 1)[1]
    if name.startswith("struct_") or name == BASELINE:
        per = json.loads(p.read_text())["result"]["public_student_scores"]
        scores[name] = {s[8:16]: v for s, v in per.items()}

folds = [(s,) for s in TRAINED]
if a.pairs:
    folds = [*TWINS, *[(s,) for s in TRAINED if not any(s in t for t in TWINS)]]
gains = []
for fold in folds:
    train = [s for s in TRAINED if s not in fold]
    pick = max(scores, key=lambda v: mean(scores[v][s] for s in train))
    for s in fold:
        gain = scores[pick][s] - scores[BASELINE][s]
        gains.append(gain)
        print(f"{s}  {pick:24}  {scores[pick][s]:6.2f}  base "
              f"{scores[BASELINE][s]:6.2f}  {gain:+6.2f}")
print(f"mean gain over {len(gains)} trained students: {mean(gains):+.2f}")
