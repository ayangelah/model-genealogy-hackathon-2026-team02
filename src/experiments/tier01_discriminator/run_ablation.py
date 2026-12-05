"""Confound check: does a pooled d survive with one feature block, or short text?

Prints pooled d = AUC(base, T) - AUC(student, T) per teacher for each setting.
usage: venv/bin/python run_ablation.py <student label> [...]
"""

import sys

import numpy as np
import run
from joblib import Parallel, delayed

SETTINGS = {
    "default": (("word", "char", "style"), 1500),
    "style": (("style",), 1500),
    "word": (("word",), 1500),
    "char": (("char",), 1500),
    "first300ch": (("word", "char", "style"), 300),
}


def pooled_d(s: str, feats: tuple, maxch: int) -> list[float]:
    run.FEATS = feats
    T = {t: {p: x["text"].strip()[:maxch] for p, x in d.items()} for t, d in TT.items()}
    M = {lab: {p: x[:maxch] for p, x in d.items()} for lab, d in MM.items()}
    base = run.LABELS[s][1]
    both = [p for p in M[s] if p in M[base]]
    return [
        run.pair(M[base], T[t], both, 0)["auc"] - run.pair(M[s], T[t], both, 0)["auc"]
        for t in run.TEACHERS
    ]


TT = run.teacher_texts()
MM = {
    lab: {p: run.answer(r) for p, r in d.items() if run.answer(r)}
    for lab, d in run.model_texts().items()
}
jobs = [(s, name) for s in sys.argv[1:] for name in SETTINGS]
res = Parallel(n_jobs=len(jobs))(
    delayed(pooled_d)(s, *SETTINGS[name]) for s, name in jobs
)
print("student  setting     " + " ".join(f"{t:>8s}" for t in run.TEACHERS))
for (s, name), d in zip(jobs, res):
    print(f"{s} {name:11s} " + " ".join(f"{x:+8.3f}" for x in np.array(d)))
