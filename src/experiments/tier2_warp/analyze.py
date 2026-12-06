"""WARP footprint and unsupervised mixture readout from trajectory.py outputs (CPU).

usage: analyze.py <caps.tsv: pid capability> <out.json> <label.jsonl>...
Mimic score per text and interval: m_it = -(nll_i(a_t+1) - nll_i(a_t)) / da (the
1/|dW| factor is constant per student and drops out under min-max normalisation).
Footprint M[k, t] = mean over capability k of the per-interval min-max normalised
m_it; the readout is softmax_k(mean_t M[k, t] / tau). Prints the footprint, the raw
per-capability loss slope, and shares for a few tau. out.json holds, per label, the
capability footprint and the t-averaged footprint per (capability, teacher) domain.
"""

import json
import sys

import numpy as np

CAPS = ("reasoning", "math", "IF", "agentic")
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
cap = dict(line.split() for line in open(sys.argv[1]))
dump = {}
for path in sys.argv[3:]:
    recs = [json.loads(x) for x in open(path)]
    nll = np.array([r["nll"] for r in recs])
    k = np.array([CAPS.index(cap[r["pid"]]) for r in recs])
    te = np.array([r["teacher"] for r in recs])
    T = nll.shape[1] - 1
    m = -(nll[:, 1:] - nll[:, :-1]) * T
    mn = (m - m.min(0)) / (m.max(0) - m.min(0))
    M = np.array([mn[k == i].mean(0) for i in range(4)])
    raw = np.array([m[k == i].mean(0) for i in range(4)])
    print(f"== {path}: {len(recs)} texts, T={T}")
    for i, c in enumerate(CAPS):
        print(
            f"  {c:9s} footprint "
            + " ".join(f"{v:.3f}" for v in M[i])
            + " | raw slope "
            + " ".join(f"{v:+.3f}" for v in raw[i])
            + f" | nll a=0 {nll[k == i, 0].mean():.3f} a=1 {nll[k == i, -1].mean():.3f}"
        )
    md = M.mean(1)
    for tau in (0.01, 0.02, 0.05):
        e = np.exp((md - md.max()) / tau)
        sh = e / e.sum()
        print(f"  tau={tau}: " + " ".join(f"{c}={v:.3f}" for c, v in zip(CAPS, sh)))
    dump[path.rsplit("/", 1)[-1].removesuffix(".jsonl")] = dict(
        cap={c: M[i].tolist() for i, c in enumerate(CAPS)},
        teacher={
            c: {t: float(mn[(k == i) & (te == t)].mean()) for t in TEACHERS}
            for i, c in enumerate(CAPS)
        },
    )
json.dump(dump, open(sys.argv[2], "w"), indent=1)
