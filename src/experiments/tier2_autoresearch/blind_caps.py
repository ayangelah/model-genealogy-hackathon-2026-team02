"""Does capability C carry which-teacher signal? (notes/predictiveness.md, follow-up)

build: predictions/autoC_<cap>.json (struct_GH_IF_IF_k1.5 with C's 0.08 cells
       replaced by calibrated GH evidence) and 2 label shuffles of C per capability
run:   dry-run the 9 payloads that have no receipt yet
"""

import json
import random
import subprocess
import sys
from statistics import mean

from blind import FLAT, NULL, PRED, ROOT, receipt, short

OUT = ROOT / "outputs" / "tier2_autoresearch" / "blind" / "payloads"
BASE = "struct_GH_IF_IF_k1.5"
CAPS = ("reasoning", "math", "agentic")
R, K, LO, HI = 0.08, 1.5, 0.02, 0.9
SEEDS = (0, 1)


def students(name):
    return json.loads((PRED / f"{name}.json").read_text())["students"]


def variant(base, cap):
    G, H = students("logit_kl_family"), students("llm_dna")
    out = json.loads(json.dumps(base))
    for s in base:
        if short(s) in NULL or short(s) == FLAT:
            continue
        x = {t: (G[s][cap][t] + H[s][cap][t]) / 2 for t in base[s][cap]}
        m = mean(x.values())
        out[s][cap] = {t: min(HI, max(LO, R + K * (v - m))) for t, v in x.items()}
    return out


def shuffled(rows, cap, seed):
    rng = random.Random(seed)
    out = json.loads(json.dumps(rows))
    for s in sorted(s for s in rows if short(s) not in NULL):
        teachers = sorted(rows[s][cap])
        perm = dict(zip(teachers, rng.sample(teachers, 8)))
        out[s][cap] = {t: rows[s][cap][perm[t]] for t in teachers}
    return out


def build():
    base = students(BASE)
    for cap in CAPS:
        rows = variant(base, cap)
        for s in rows:
            for c in rows[s]:
                if c != cap or short(s) in NULL or short(s) == FLAT:
                    assert rows[s][c] == base[s][c], (s, c)
        doc = {"method": f"autoC_{cap}", "base": BASE, "k": K, "students": rows}
        (PRED / f"autoC_{cap}.json").write_text(json.dumps(doc, indent=1) + "\n")
        for k in SEEDS:
            tag = f"blind_autoC_{cap}_shuf{k}"
            new = shuffled(rows, cap, k)
            doc = {"method": tag, "students": new}
            (OUT / f"{tag}.json").write_text(json.dumps(doc, indent=1))
    print("built")


def run():
    files = [PRED / f"autoC_{c}.json" for c in CAPS]
    files += [OUT / f"blind_autoC_{c}_shuf{k}.json" for c in CAPS for k in SEEDS]
    for f in files:
        if receipt(f.stem):
            continue
        r = subprocess.run(
            [sys.executable, ROOT / "src/experiments/tier01/dryrun.py", f]
            + ["--name", f.stem],
            capture_output=True,
            text=True,
        )
        msg = r.stdout.splitlines()[0] if r.returncode == 0 else r.stdout + r.stderr
        print(msg, flush=True)
        if r.returncode:
            sys.exit(1)


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1]]()
