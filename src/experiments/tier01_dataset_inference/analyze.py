"""Dataset inference (Maini et al. 2024) on score.py outputs -> presence probabilities.

Per text: membership features (higher = more member-like): mean log-prob, -NLL/zlib
bytes, Min-K% (k=10,20), Max-K% (k=10), Min-K%++ (k=10,20), median log-prob.
A contrast takes model minus reference on the same text. Per capability x teacher, a
paired difference d(pid) = contrast(teacher) - mean contrast(other teachers) removes
prompt difficulty. As in the paper's aggregation, a linear combination of features
is learned on half the prompts (non-negative diagonal Fisher weights, so it can only
reward membership-like shifts) and tested one-sided on the other half; z is averaged
over random splits.

Reference = the student's base: kept as diagnostics only. Every diverged student
gains on every teacher's text, and z mostly ranks how learnable a teacher's style is
(dry run 50.99, below the 0.22 constant's 61.1). Reference = a twin student (same
base, much closer to it than to the base): shared training cancels, so the null is
plausible; this drives the predictions. See README.md.
"""

import argparse
import json
import math
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import CAPS, LABELS, NO_TEXT, TEACHERS, prompts, teacher_texts  # noqa: E402

PRIOR = 0.22  # brief: best constant over the 9 public students
FLOOR = 0.02  # presence for a student indistinguishable from its base
# Two of the 9 public students hold no teacher, so the other 7 average 0.22 * 9 / 7.
RATE = PRIOR * 9 / 7
TWIN_HI = 0.6  # twin evidence only raises a cell, and never past this
DIVERGED = 0.01  # nats/token
TWIN = 0.3  # twin if their gap is < 0.3 x their divergence from the base
DELTA = 2.0  # presence shifts z by 2 null sds: a just-detectable effect
SPLITS = 50
FAMILY = (("large", "large3"), ("maverick", "muse"))


def features(r, zbytes):
    lp = np.array(r["logp"])
    pp = np.sort((lp - np.array(r["mu"])) / np.maximum(np.array(r["sigma"]), 1e-3))
    s = np.sort(lp)
    n = len(s)

    def low(a, k):
        return a[: max(1, math.ceil(k * n))].mean()

    return np.array(
        [
            s.mean(),
            s.sum() / (zbytes * n / r["n_answer_full"]),
            low(s, 0.1),
            low(s, 0.2),
            s[-max(1, math.ceil(0.1 * n)) :].mean(),
            low(pp, 0.1),
            low(pp, 0.2),
            np.median(s),
        ]
    )


def tstat(x):
    """One-sample t of mean(x) > 0 (0 when x has no spread)."""
    sd = np.std(x, ddof=1)
    return 0.0 if sd == 0 else float(np.mean(x) / (sd / len(x) ** 0.5))


def crossfit_z(d, rng):
    """One-sided held-out test that w.d > 0, w >= 0 learned on the other half."""
    n = len(d)
    zs = []
    for _ in range(SPLITS):
        perm = rng.permutation(n)
        halves = (perm[: n // 2], perm[n // 2 :])
        ts = []
        for a, b in (halves, halves[::-1]):
            w = np.clip(d[a].mean(0) / (d[a].var(0) + 1e-12), 0, None)
            s = d[b] @ w
            sd = s.std(ddof=1)
            ts.append(0.0 if not w.any() or sd == 0 else tstat(s))
        zs.append(sum(ts) / 2**0.5)
    return float(np.mean(zs))


def contrast(model, ref, probes):
    """Per capability: divergence stats and standardised paired d per teacher/pid."""
    out = {}
    for cap in CAPS:
        by_pid = defaultdict(dict)
        for (t, pid), v in model.items():
            if probes[pid]["capability"] == cap:
                by_pid[pid][t] = v - ref[t, pid]
        allv = np.array([v for d in by_pid.values() for v in d.values()])
        scale = allv.std(0) + 1e-12
        d = {
            t: {
                p: (by_pid[p][t] - np.mean([v for u, v in r.items() if u != t], 0))
                / scale
                for p, r in by_pid.items()
                if t in r and len(r) >= 4
            }
            for t in TEACHERS
        }
        cell = {
            # mean |delta log-prob| per token, and its signed mean
            "divergence": float(np.abs(allv[:, 0]).mean()),
            "shift": float(allv[:, 0].mean()),
            "teachers": {
                t: {
                    "n": len(d[t]),
                    "effect": float(np.mean([v[0] for v in d[t].values()])) * scale[0],
                    # absolute: the model gained log-prob over ref on t's texts
                    "abs_z": tstat([by_pid[p][t][0] for p in d[t]]),
                }
                for t in TEACHERS
            },
        }
        # same-family split: does t gain more than its sibling on shared prompts?
        for t, u in FAMILY:
            x = [r[t][0] - r[u][0] for r in by_pid.values() if t in r and u in r]
            cell["teachers"][t]["vs_" + u] = tstat(x)
            cell["teachers"][u]["vs_" + t] = -tstat(x)
        out[cap] = (cell, d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path, help="dir with <label>.jsonl from score.py")
    ap.add_argument("pred", type=Path)
    ap.add_argument("diag", type=Path)
    args = ap.parse_args()
    probes = prompts()
    zb = {
        (t, pid): len(zlib.compress(r["text"].encode()))
        for t, recs in teacher_texts().items()
        for pid, r in recs.items()
    }
    F = {}
    for label in LABELS:
        rows = [json.loads(x) for x in (args.scores / f"{label}.jsonl").open()]
        F[label] = {
            (r["teacher"], r["pid"]): features(r, zb[r["teacher"], r["pid"]])
            for r in rows
        }
        if F[label].keys() != zb.keys():
            raise ValueError(f"{label}: scored texts differ from the corpus")
    rng = np.random.default_rng(0)
    students = {label: v for label, v in LABELS.items() if v[1] is not None}
    vs_base, diverged = {}, []
    for label, (sid, base) in students.items():
        c = contrast(F[label], F[base], probes)
        vs_base[label] = {cap: cell for cap, (cell, _) in c.items()}
        if np.mean([cell["divergence"] for cell in vs_base[label].values()]) < DIVERGED:
            continue  # reproduces its base: no teacher
        diverged.append(label)
        for cap, (cell, d) in c.items():
            for t, info in cell["teachers"].items():
                info["z"] = crossfit_z(np.array(list(d[t].values())), rng)
        calibrate(vs_base[label], PRIOR)
    twins, vs_twin = {}, {}
    for a in diverged:
        for b in diverged:
            if a < b and LABELS[a][1] == LABELS[b][1]:
                gap = np.mean([abs(F[a][k][0] - F[b][k][0]) for k in F[a]])
                div = min(
                    np.mean([c["divergence"] for c in vs_base[x].values()])
                    for x in (a, b)
                )
                if gap < TWIN * div:
                    twins[a], twins[b] = b, a
    for a, b in twins.items():
        c = contrast(F[a], F[b], probes)
        vs_twin[a] = {cap: cell for cap, (cell, _) in c.items()}
        for cap, (cell, d) in c.items():
            for t, info in cell["teachers"].items():
                info["z"] = crossfit_z(np.array(list(d[t].values())), rng)
        calibrate(vs_twin[a], RATE)
    args.diag.write_text(
        json.dumps(dict(twins=twins, vs_base=vs_base, vs_twin=vs_twin), indent=1)
    )
    pred = {}
    for label, (sid, _) in students.items():
        pred[sid] = {}
        for cap in CAPS:
            if label not in diverged:
                pred[sid][cap] = dict.fromkeys(TEACHERS, FLOOR)
            elif label not in twins:
                pred[sid][cap] = dict.fromkeys(TEACHERS, RATE)
            else:
                cell = vs_twin[label][cap]["teachers"]
                pred[sid][cap] = {
                    t: min(TWIN_HI, max(RATE, cell[t]["post"])) for t in TEACHERS
                }
    for sid in NO_TEXT:
        pred[sid] = {cap: dict.fromkeys(TEACHERS, PRIOR) for cap in CAPS}
    args.pred.write_text(
        json.dumps({"method": "dataset_inference", "students": pred}, indent=1)
    )


def calibrate(cells, prior):
    """Empirical-null calibration of one contrast's z (all capabilities).

    Teachers' texts differ in style and in how learnable they are, so z is not
    N(0,1) even for absent teachers. Following Efron's empirical null, centre each
    capability's 8 z at their median (most teachers are absent) and scale by the
    pooled MAD. A one-sided likelihood ratio for a shift of DELTA null-sds then moves
    the prior: logit p = logit(prior) + DELTA z' - DELTA^2/2.
    """
    r = {
        (cap, t): info["z"] - np.median([i["z"] for i in cell["teachers"].values()])
        for cap, cell in cells.items()
        for t, info in cell["teachers"].items()
    }
    s0 = 1.4826 * np.median(np.abs(list(r.values())))
    for (cap, t), x in r.items():
        z = x / s0
        logit = math.log(prior / (1 - prior)) + DELTA * z - DELTA**2 / 2
        cells[cap]["teachers"][t]["z_null"] = z
        cells[cap]["teachers"][t]["post"] = 1 / (1 + math.exp(-logit))


if __name__ == "__main__":
    main()
