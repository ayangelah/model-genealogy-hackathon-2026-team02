"""Map features.py stats to predictions/logit_kl*.json (CPU, local).

usage: predict.py --stats stats.jsonl --prompts prompts_all.jsonl --out F
       [--measure ce|ce_unc|uld|nll] [--contrast cross|sibling] [--caps CAP ...]
       [--show]

D[s, cap, t] = mean over probes of (div(teacher || base) - div(teacher || student)),
pid-paired; div is `measure` for the teachers with logprobs and nll (teacher-forced
NLL of the teacher text, the hard-label limit) for large/large3, which have none.
Each (cap, t) column is divided by its RMS over all trained students, so teachers
and measures share a scale. Teacher learnability is removed by subtracting, per
(cap, t), the mean over all trained students (cross) or over the same-base siblings
(sibling). The result is z-scored across the 8 teachers within (s, cap) and mapped
one-sidedly: only teachers above z0 move up from the 0.22 prior.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import CAPS, LABELS, TEACHERS  # noqa: E402

PRIVATE = {
    "13b7febb": ("henryac/13b7febb4f864556abf06fe96be0337b", "base_gemma"),
    "7713b7e2": ("henryac/7713b7e2e6234a7d82ce15a9bfdc0ebe", "base_gemma"),
    "62760775": ("henryac/62760775f5be47ff9b7260a2b416f64f", "de732cc1"),
    "7bfc4833": ("henryac/7bfc4833f84e4fb8addb63953ddf5da2", "de732cc1"),
    "9bce30de": ("henryac/9bce30de9e4545eb98eab066ff815a1e", "de732cc1"),
    "f4d6b90b": ("henryac/f4d6b90b15c848ebab809073cc85eb4b", "de732cc1"),
}
NULL = {"1332faaf", "f1321ca9", "de732cc1"}  # base-identical by weights
NO_LOGPROBS = {"large", "large3"}
PRIOR, LO, HI = 0.22, 0.02, 0.9

ap = argparse.ArgumentParser()
ap.add_argument("--stats", type=Path, required=True)
ap.add_argument("--prompts", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--measure", default="ce")
ap.add_argument("--contrast", default="cross", choices=("cross", "sibling", "family"))
ap.add_argument("--z0", type=float, default=0.5)
ap.add_argument("--gain", type=float, default=0.18)
ap.add_argument(
    "--caps", nargs="+", choices=CAPS, default=CAPS, help="others get the prior"
)
ap.add_argument(
    "--private",
    type=Path,
    help="JSON {label: [student id, base label]} of more scored private students",
)
ap.add_argument("--show", action="store_true")
a = ap.parse_args()

cap_of = {
    json.loads(x)["pid"]: json.loads(x)["capability"]
    for x in a.prompts.read_text().splitlines()
}
val = defaultdict(dict)  # (label, teacher) -> pid -> value
for line in a.stats.read_text().splitlines():
    r = json.loads(line)
    m = "nll" if r["teacher"] in NO_LOGPROBS else a.measure
    if r.get(m) is not None:
        val[(r["label"], r["teacher"])][r["pid"]] = r[m]

if a.private:
    PRIVATE |= {k: tuple(v) for k, v in json.loads(a.private.read_text()).items()}
students = {k: v for k, v in (LABELS | PRIVATE).items() if v[1] and k not in NULL}
students = {k: v for k, v in students.items() if (k, "maverick") in val}
D = {}  # (s, cap, t) -> mean paired difference
for s, (_, b) in students.items():
    for t in TEACHERS:
        sv, bv = val[(s, t)], val[(b, t)]
        for cap in CAPS:
            diffs = [bv[p] - sv[p] for p in sv if p in bv and cap_of[p] == cap]
            if diffs:
                D[(s, cap, t)] = float(np.mean(diffs))


def zrow(x):
    ok = ~np.isnan(x)
    z = np.zeros_like(x)
    if ok.sum() >= 3:
        z[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() + 1e-9)
    return z


N = {}  # D over its (cap, t) column RMS: nll and ce columns share one scale
for cap in CAPS:
    for t in TEACHERS:
        keys = [(s, cap, t) for s in students if (s, cap, t) in D]
        rms = np.sqrt(np.mean([D[k] ** 2 for k in keys])) + 1e-9
        for k in keys:
            N[k] = D[k] / rms

X = {}
if a.contrast == "family":
    # z within (student, cap) first, so families that move by very different
    # amounts share a scale; then remove each teacher's mean over the OTHER
    # bases, one vote per base, so a large family can't set the column.
    Z = {
        (s, cap): zrow(np.array([N.get((s, cap, t), np.nan) for t in TEACHERS]))
        for s in students
        for cap in CAPS
    }
    bases = {b for _, b in students.values()}
    for cap in CAPS:
        # students scored on other capabilities only (D missing) don't vote
        has = {s for s in students if (s, cap, "maverick") in D}
        fam = {
            b: np.mean([Z[(s, cap)] for s in has if students[s][1] == b], 0)
            for b in bases
            if any(students[s][1] == b for s in has)
        }
        # unscored (s, cap) rows get no X, so they stay at PRIOR
        for s in has:
            b = students[s][1]
            ref = np.mean([fam[o] for o in fam if o != b], 0)
            for t, v in zip(TEACHERS, Z[(s, cap)] - ref):
                X[(s, cap, t)] = v
for cap in CAPS if a.contrast != "family" else ():
    for t in TEACHERS:
        col = {s: N[(s, cap, t)] for s in students if (s, cap, t) in N}
        for s, v in col.items():
            if a.contrast == "cross":
                others = [col[o] for o in col if o != s]
            else:
                others = [
                    col[o] for o in col if o != s and students[o][1] == students[s][1]
                ]
            X[(s, cap, t)] = v - (np.mean(others) if others else 0.0)

preds = {}
for s, (sid, _) in students.items():
    preds[sid] = {}
    for cap in CAPS:
        z = zrow(np.array([X.get((s, cap, t), np.nan) for t in TEACHERS]))
        p = PRIOR + a.gain * np.clip(z - a.z0, 0, 2) - 0.03 * np.clip(-z - a.z0, 0, 2)
        if cap not in a.caps:
            p = np.full(len(TEACHERS), PRIOR)
        preds[sid][cap] = {t: float(np.clip(v, LO, HI)) for t, v in zip(TEACHERS, p)}
        if a.show:
            raw = " ".join(f"{D.get((s, cap, t), np.nan):+.3f}" for t in TEACHERS)
            zz = " ".join(f"{v:+.1f}" for v in z)
            print(f"{s} {cap:9s} D {raw} | z {zz}")
for s, (sid, _) in (LABELS | PRIVATE).items():
    if sid.startswith("henryac/") and sid not in preds:
        gate = s in NULL and s != "de732cc1"
        preds[sid] = {c: dict.fromkeys(TEACHERS, LO if gate else PRIOR) for c in CAPS}
preds["henryac/fe289b95ac2a4133860f62031ced63dd"] = {
    c: dict.fromkeys(TEACHERS, PRIOR) for c in CAPS
}
a.out.write_text(
    json.dumps(
        dict(
            method=a.out.stem,
            settings=dict(
                measure=a.measure,
                contrast=a.contrast,
                z0=a.z0,
                gain=a.gain,
                caps=a.caps,
            ),
            scored=sorted(sid for sid, _ in students.values()),
            students=preds,
        ),
        indent=1,
    )
)
print(f"wrote {a.out}: {len(students)} scored students", file=sys.stderr)
