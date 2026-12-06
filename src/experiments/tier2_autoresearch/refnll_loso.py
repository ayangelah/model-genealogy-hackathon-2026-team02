"""Leave-one-out and leave-pair-out selection over the refnll variants (blind).

For each held-out trained public student (or same-base pair), pick the variant with
the best mean per-student score on the remaining trained students, then compare the
held-out student's score under that pick with its score under a reference variant.
Reads the latest dry-run receipt per variant name from outputs/tier01/dryruns/.
"""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
VARIANTS = (
    "const_IF0.3_r0.08", "struct_GH_IF_IF_k1.5",
    "ref_IF_s0.05", "ref_IF_s0.1", "ref_IF_s0.15", "ref_reasoning_s0.1",
    "ref_math_s0.1", "ref_agentic_s0.1", "ref_all4_s0.1", "ref_pool_s0.1",
    "ref_GH_IF_s0.1", "ref_GH_IF_s0.15",
)
PAIRS = (("378bfb1c", "d0f25bd6"), ("397bf05a", "5ea7dcfd"), ("fc7a68f0", "d3b3835d"),
         ("fe289b95",))


def scores(name):
    f = sorted((ROOT / "outputs/tier01/dryruns").glob(f"*_{name}.json"))[-1]
    per = json.loads(f.read_text())["result"]["public_student_scores"]
    return {k.split("/")[1][:8]: v for k, v in per.items()}


S = {v: scores(v) for v in VARIANTS}
STUDENTS = [s for p in PAIRS for s in p]
for ref in ("const_IF0.3_r0.08", "struct_GH_IF_IF_k1.5"):
    for label, folds in (("one", [(s,) for s in STUDENTS]), ("pair", PAIRS)):
        gains, picks = [], []
        for held in folds:
            rest = [s for s in STUDENTS if s not in held]
            pick = max(VARIANTS, key=lambda v: mean(S[v][s] for s in rest))
            picks.append(pick)
            gains += [S[pick][s] - S[ref][s] for s in held]
        print(f"vs {ref}, leave-{label}-out: mean gain {mean(gains):+.2f} "
              f"per student {[round(g, 1) for g in gains]} picks {sorted(set(picks))}")
