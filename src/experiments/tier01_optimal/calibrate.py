"""Blind, loss-optimal calibration of the tier01 methods.

Spec frozen before any dry run.

Model (no labels are used anywhere; the only inputs are method outputs and the
constant-prior dry runs that set the priors):

1. Priors. Trained students: a teacher is used in some capability with probability
   PI_T; given that, each capability uses it independently with probability R, so the
   cell prior is PI_T * R = 0.28 (the rate the constant dry runs imply once the copies
   are gated out). Copies of their base get COPY_P everywhere.
2. Cell evidence (methods A, B, C, E, F). Each gives z per (student, capability,
   teacher): student-minus-base shift over its bootstrap SE. Per method, z over all
   trained cells is fitted as (1 - 0.28) N(mu0, s0) + 0.28 N(mu1, s1), with
   mu1 >= mu0 and s1 >= s0: mu0, s0 are the median and MAD of all z, and mu1, s1
   are fitted by grid ML on z >= mu0 only, the mixture truncated at mu0 (amended
   after the audit: EM on all z let a negative tail widen s1 until mu1 = mu0). If
   the upper tails don't separate, (mu1 + s1 - mu0 - s0) / s0 < MIN_SEP, the
   method is uninformative and contributes nothing. (Amended before any dry run:
   the first gate, (mu1 - mu0) / s0, missed methods whose present cells show as a
   wider upper tail rather than a shifted mean.)
   z below mu0 is raised to mu0 (one-sided: being pushed
   away from a teacher is not evidence of absence, since fine-tuning moves every
   teacher). log LR = log N1(z) / N0(z), clipped to +-log(LR_CAP).
   A, B, E and F read the same generations, so they count as ONE source: the mean of
   their available log LRs. C is a second source; the two are added.
3. Teacher evidence (method D, identity probes). A family is "named" if the
   student's mention count is improbable under its base rate + EPS_FP (one-sided
   binomial tail < 0.001). P(named | teacher used) = THETA; P(named | teacher absent)
   = EPS_FP + PI_T * THETA * (number of same-name teachers), since "Mistral" or "Meta"
   fits two teachers.
4. Posterior, exact under the model: w1 = PI_T * LR_T * prod_c (R LR_c + 1 - R),
   w0 = 1 - PI_T, P_T = w1 / (w0 + w1), q_c = R LR_c / (R LR_c + 1 - R).
5. Submitted values minimise expected loss under the scoring rule (notes/metric.md):
   W_T E[(max_c p_c - Y_T)^2] + W_C sum_c E[(p_c - y_c)^2]. Every cell takes
   P_T q_c, except the capability with the largest q_c, which takes
   (W_T P_T + W_C P_T q_j) / (W_T + W_C).

6. Per-capability variants (opt_<method>_<cap>): the method's evidence is used in
   that one capability only; every other capability gets the no-evidence cell
   value PI_C, and the teacher-max cell sits on the evidenced capability. (Amended
   after the audit: off capabilities used to copy opt_prior, whose teacher-max cell
   sits on reasoning, so every non-reasoning variant carried a second max cell.)

usage: calibrate.py  (writes predictions/opt_*.json; sends nothing)
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SIG = Path(__file__).resolve().parent / "signals"
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
)
CAPS = ("reasoning", "math", "IF", "agentic")

PI_C, PI_T = 0.28, 0.45
R = PI_C / PI_T
COPY_P = 0.02
# generations byte-identical to their base (notes/students.md)
COPIES = ("1332faaf", "f1321ca9")
MIN_SEP, LR_CAP = 0.5, 20.0
THETA, EPS_FP, NAMED_ALPHA = 0.15, 0.005, 1e-3
MATES = {
    "large": ["large3"],
    "large3": ["large"],
    "muse": ["maverick"],
    "maverick": ["muse"],
}
W_T, W_C = 50 / 8, 30 / 32
CLUSTERS = {"AEBF": ("A", "B", "E", "F"), "C": ("C",)}
WEIGHTS_ONLY = "henryac/fe289b95ac2a4133860f62031ced63dd"


def normal_logpdf(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - math.log(s)


def fit(zs):
    """One-sided fit: the null is the robust bulk (median, MAD of all z), and
    mu1, s1 maximise the likelihood of the z >= mu0 cells under the mixture
    truncated at mu0, so a strong negative tail (fine-tuning pushes some students far
    from every teacher) cannot widen s1, and a pure null fits mu1 = mu0, s1 = s0."""
    z = np.asarray(zs, float)
    mu0 = float(np.median(z))
    s0 = max(1.4826 * float(np.median(np.abs(z - mu0))), 1e-3)
    up = z[z >= mu0]
    l0 = (1 - PI_C) * np.exp(normal_logpdf(up, mu0, s0))
    best = (-math.inf, mu0, s0)
    for mu1 in np.linspace(mu0, float(up.max()), 200):
        for s1 in np.linspace(s0, max(s0, float(up.max()) - mu0), 200):
            l1 = PI_C * np.exp(normal_logpdf(up, mu1, s1))
            # mixture mass above mu0: the null puts half its weight there
            mass = (1 - PI_C) / 2 + PI_C * math.erfc((mu0 - mu1) / (s1 * 2**0.5)) / 2
            ll = float(np.sum(np.log(l0 + l1))) - len(up) * math.log(mass)
            best = max(best, (ll, float(mu1), float(s1)))
    _, mu1, s1 = best
    return {
        "mu0": mu0,
        "s0": s0,
        "mu1": mu1,
        "s1": s1,
        "sep": (mu1 + s1 - mu0 - s0) / s0,
    }


def log_lr(z, f):
    if z is None or f["sep"] < MIN_SEP:
        return 0.0
    z = max(z, f["mu0"])
    v = normal_logpdf(z, f["mu1"], f["s1"]) - normal_logpdf(z, f["mu0"], f["s0"])
    return max(-math.log(LR_CAP), min(math.log(LR_CAP), v))


def binom_tail(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def identity_lr(counts):
    """Teacher-level LR per (student id, teacher) from identity mention rates."""
    out = {}
    for v in counts.values():
        if v["base"] is None:
            continue
        base = counts[v["base"]]
        n = v["n"]
        for t in TEACHERS:
            k = round(v["rate"][t] * n)
            named = binom_tail(k, n, min(1.0, base["rate"][t] + EPS_FP)) < NAMED_ALPHA
            p_abs = EPS_FP + PI_T * THETA * len(MATES.get(t, []))
            out[(v["sid"], t)] = THETA / p_abs if named else (1 - THETA) / (1 - p_abs)
    return out


def submit_values(p_t, q, caps_on=CAPS):
    # the teacher-max cell goes to an evidenced capability; ties break in caps_on
    # order, so a one-capability variant never puts it on a no-evidence capability
    j = max(caps_on, key=q.get)
    cells = {c: p_t * q[c] for c in CAPS}
    cells[j] = (W_T * p_t + W_C * p_t * q[j]) / (W_T + W_C)
    return {c: min(0.99, max(0.01, v)) for c, v in cells.items()}


def main():
    sig = {m: json.loads((SIG / f"{m}.json").read_text())["students"] for m in "ABCEF"}
    students = sorted({s for m in sig.values() for s in m} | {WEIGHTS_ONLY})
    trained = [s for s in students if not s.split("/")[-1].startswith(COPIES)]
    fits = {}
    for m, d in sig.items():
        zs = [
            d[s][c][t]
            for s in trained
            if s in d
            for c in CAPS
            for t in TEACHERS
            if d[s].get(c, {}).get(t) is not None
        ]
        fits[m] = fit(zs)
    id_lr = identity_lr(json.loads((SIG / "D_counts.json").read_text()))

    def predict(use, caps_on=CAPS):
        out = {}
        for s in students:
            if s.split("/")[-1].startswith(COPIES):
                out[s] = {c: dict.fromkeys(TEACHERS, COPY_P) for c in CAPS}
                continue
            out[s] = {c: {} for c in CAPS}
            for t in TEACHERS:
                lr_c = {}
                for c in CAPS:
                    total = 0.0
                    if c not in caps_on:
                        lr_c[c] = 1.0
                        continue
                    for members in CLUSTERS.values():
                        vals = [
                            log_lr(sig[m].get(s, {}).get(c, {}).get(t), fits[m])
                            for m in members
                            if m in use
                        ]
                        if vals:
                            total += sum(vals) / len(vals)
                    lr_c[c] = math.exp(total)
                lr_t = id_lr.get((s, t), 1.0) if "D" in use else 1.0
                w1 = PI_T * lr_t * math.prod(R * x + 1 - R for x in lr_c.values())
                p_t = w1 / (w1 + 1 - PI_T)
                q = {c: R * x / (R * x + 1 - R) for c, x in lr_c.items()}
                for c, v in submit_values(p_t, q, caps_on).items():
                    # off capabilities get the symmetric no-evidence cell value
                    out[s][c][t] = v if c in caps_on else PI_C
        return out

    variants = {
        "prior": "",
        "A": "A",
        "B": "B",
        "C": "C",
        "D": "D",
        "E": "E",
        "F": "F",
        "all": "ABCDEF",
    }
    runs = {name: predict(set(use)) for name, use in variants.items()}
    for name, use in variants.items():
        if use:
            for c in CAPS:
                runs[f"{name}_{c}"] = predict(set(use), (c,))
    for name, preds in runs.items():
        doc = {"method": f"opt_{name}", "students": preds}
        (ROOT / "predictions" / f"opt_{name}.json").write_text(
            json.dumps(doc, indent=1)
        )
    (SIG.parent / "fits.json").write_text(json.dumps(fits, indent=1))
    print(
        json.dumps({m: {k: round(v, 3) for k, v in f.items()} for m, f in fits.items()})
    )


if __name__ == "__main__":
    main()
