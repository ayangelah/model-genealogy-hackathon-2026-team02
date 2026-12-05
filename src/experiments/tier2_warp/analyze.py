"""WARP footprint and unsupervised mixture readout from trajectory.py outputs (CPU).

usage: analyze.py <caps.tsv: pid capability> <label.jsonl>...
Mimic score per text and interval: m_it = -(nll_i(a_t+1) - nll_i(a_t)) / da (the
1/|dW| factor is constant per student and drops out under min-max normalisation).
Footprint M[k, t] = mean over capability k of the per-interval min-max normalised
m_it; the readout is softmax_k(mean_t M[k, t] / tau). Prints the footprint, the raw
per-capability loss slope, and shares for a few tau.
"""

import json
import sys

import numpy as np

CAPS = ("reasoning", "math", "IF", "agentic")
cap = dict(line.split() for line in open(sys.argv[1]))
for path in sys.argv[2:]:
    recs = [json.loads(x) for x in open(path)]
    nll = np.array([r["nll"] for r in recs])
    k = np.array([CAPS.index(cap[r["pid"]]) for r in recs])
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
