"""Leave-one-student-out estimate for the struct_* variants, from dry-run receipts.

For each held-out trained student, pick the variant (baseline included) with the
best mean per-student score on the other trained students, then report its score
on the held-out student against the baseline's. --pairs holds out the three
pairs with near-identical baseline scores and method rows together. --planned
drops the three k=1.5 runs added after the first batch had been seen.

The baseline shape (IF 0.30, r 0.08) and every struct_* variant's q and r were
chosen on all public students. --nested selects the shape inside each fold too:
the const_* receipt (cap, q, r) best on the training students, then the struct_*
variant best on them at q 0.30 / r 0.08, rebuilt at the fold's q and r from
its dry-run payload (receipt nested_<variant>_q<q>_r<r>). The gain is reported
against the fixed baseline and against the fold's constant. Missing rebuilds are
written to --build DIR for tier01/dryrun.py.

usage: struct_loso.py [--pairs] [--planned] [--nested [--build DIR]]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
BASELINE = "const_IF0.3_r0.08"
TRAINED = ("378bfb1c", "d0f25bd6", "397bf05a", "5ea7dcfd", "fc7a68f0", "d3b3835d",
           "fe289b95")
TWINS = (("378bfb1c", "d0f25bd6"), ("397bf05a", "5ea7dcfd"), ("fc7a68f0", "d3b3835d"))
LATE = ("struct_G_IF_IF_k1.5", "struct_H_IF_IF_k1.5", "struct_TGH_IF_IF_k1.5")

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", action="store_true")
ap.add_argument("--planned", action="store_true")
ap.add_argument("--nested", action="store_true")
ap.add_argument("--build", type=Path)
a = ap.parse_args()

scores, consts, nested, receipts = {}, {}, {}, {}
for p in sorted((ROOT / "outputs/tier01/dryruns").glob("*.json")):
    name = p.stem.split("_UTC_", 1)[1]
    if a.planned and name in LATE:
        continue
    per = json.loads(p.read_text())["result"]["public_student_scores"]
    per = {s[8:16]: v for s, v in per.items()}
    if name.startswith("struct_") or name == BASELINE:
        scores[name] = per
        receipts[name] = p
    if name.startswith("const_") and name != "const_agentic_recheck":
        consts[name] = per
    if name.startswith("nested_"):
        nested[name] = per

folds = [(s,) for s in TRAINED]
if a.pairs:
    folds = [*TWINS, *[(s,) for s in TRAINED if not any(s in t for t in TWINS)]]


def best(table, train):
    return max(table, key=lambda v: mean(table[v][s] for s in train))


def rebuild(variant, q, r):
    # From the scored receipt, not struct.py: the G/H inputs have changed since.
    # No IF cell of a k variant sits at a clip bound, so moving q is a shift.
    rows = json.loads(receipts[variant].read_text())["payload"]
    for row in rows.values():
        if all(v == 0.02 for c in row.values() for v in c.values()):
            continue
        flat = len(set(row["IF"].values())) == 1
        for c, cells in row.items():
            for t, v in cells.items():
                if c != "IF":
                    cells[t] = r
                elif flat or not variant.endswith("_raw"):
                    cells[t] = v + q - 0.30
    name = f"nested_{variant[7:]}_q{q:g}_r{r:g}"
    a.build.mkdir(parents=True, exist_ok=True)
    path = a.build / f"{name}.json"
    path.write_text(json.dumps({"method": name, "students": rows}, indent=1) + "\n")
    print(f"built {path}")


gains, vs_const, missing = [], [], set()
for fold in folds:
    train = [s for s in TRAINED if s not in fold]
    pick = best(scores, train)
    if not a.nested:
        for s in fold:
            gain = scores[pick][s] - scores[BASELINE][s]
            gains.append(gain)
            print(f"{s}  {pick:24}  {scores[pick][s]:6.2f}  base "
                  f"{scores[BASELINE][s]:6.2f}  {gain:+6.2f}")
        continue
    shape = best(consts, train)
    cap, q, r = re.fullmatch(r"const_(\D+)([\d.]+)_r([\d.]+)", shape).groups()
    if cap != "IF":
        sys.exit(f"{fold}: {shape} puts q outside IF; rebuild only moves IF")
    if pick == BASELINE:
        label, rows = shape, consts[shape]
    elif shape == BASELINE:
        label, rows = pick, scores[pick]
    else:
        label = f"nested_{pick[7:]}_q{float(q):g}_r{float(r):g}"
        if label not in nested:
            missing.add((pick, float(q), float(r)))
            continue
        rows = nested[label]
    for s in fold:
        gain = rows[s] - scores[BASELINE][s]
        gains.append(gain)
        vs_const.append(rows[s] - consts[shape][s])
        print(f"{s}  {label:36}  {rows[s]:6.2f}  base {scores[BASELINE][s]:6.2f} "
              f"{gain:+6.2f}  fold const {consts[shape][s]:6.2f} {vs_const[-1]:+6.2f}")
if missing:
    for m in sorted(missing):
        if a.build:
            rebuild(*m)
        else:
            print(f"missing receipt for {m}; rerun with --build DIR")
    sys.exit(1)
print(f"mean gain over {len(gains)} trained students: {mean(gains):+.2f}")
if a.nested:
    print(f"mean gain over the fold's own constant: {mean(vs_const):+.2f}")
