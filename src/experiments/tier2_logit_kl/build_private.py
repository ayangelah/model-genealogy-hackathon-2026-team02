"""Private rows of logit_kl_family from a predict.py run over the enlarged pool.

usage: build_private.py --pool POOL.json --public predictions/logit_kl_family.json
       --out predictions/logit_kl_family_private.json

POOL.json is predict.py --contrast family --caps IF --private private_bases.json
on public + private stats. Keeps IF cells for the scored Gemma and gpt-oss private
students; every other private cell (other capabilities, Apertus students scored
against the de732cc1 proxy, weights-only and unscored students) gets 0.22.
Reports how far the public rows moved when the pool grew.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genealogy.models import CHALLENGE_PRIVATE_MODELS  # noqa: E402

PRIOR = 0.22
CAPS = ("reasoning", "math", "IF", "agentic")
APERTUS = {"62760775", "7bfc4833", "9bce30de", "f4d6b90b", "de732cc1"}

ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=Path, required=True)
ap.add_argument("--public", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
pool = json.loads(a.pool.read_text())
scored, pool = set(pool["scored"]), pool["students"]
public = json.loads(a.public.read_text())["students"]

moved = [
    abs(pool[s]["IF"][t] - public[s]["IF"][t])
    for s in public
    if s in pool
    for t in public[s]["IF"]
]
print(f"public IF cells: max change {max(moved):.4f} when the pool grows")

rows, covered = {}, []
for m in CHALLENGE_PRIVATE_MODELS:
    sid, label = m.repo_id, m.repo_id.split("/")[1][:8]
    rows[sid] = {c: dict.fromkeys(m.possible_teachers, PRIOR) for c in CAPS}
    if sid in scored and label not in APERTUS and not m.weights_only:
        vals = pool[sid]["IF"]
        assert all(0.02 <= v <= 0.9 for v in vals.values()), (sid, vals)
        rows[sid]["IF"] = {t: vals[t] for t in m.possible_teachers}
        covered.append(label)
a.out.write_text(
    json.dumps(
        dict(
            method="logit_kl_family_private",
            covered_IF=sorted(covered),
            students=rows,
        ),
        indent=1,
    )
)
print(f"wrote {a.out}: {len(rows)} private students, IF scored for {len(covered)}")
