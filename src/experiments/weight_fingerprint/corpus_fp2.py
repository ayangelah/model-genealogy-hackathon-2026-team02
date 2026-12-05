"""Corpus fingerprint, second version (development: all public keys are open).

Changes from corpus_fp.py, after its AUC of 0.49:
- Joint regression instead of distinctive-token means: per token t, the student's
  log-edit residual is regressed on every teacher's log(1 + count_T(t)) at once plus
  the pooled count, so a teacher's coefficient is what its own usage adds beyond
  "common chat token". Score = that coefficient's t-statistic.
- Sibling contrast: optionally subtract the mean residual of the other trained
  students on the same base (private ones included; they need no labels), which
  cancels the shared training recipe.
Final answers ("text") only: reasoning traces scored worse in corpus_fp.py.
"""

import json
import sys

import numpy as np
import st
from corpus_fp import STUDENTS, TEACHERS, auc, counts, row_edit, used
from tokenizers import Tokenizer


def residual(dn: np.ndarray, bn: np.ndarray) -> np.ndarray:
    ok = dn > 0
    x, y = np.log(bn + 1e-12), np.log(dn + 1e-12)
    coef = np.polyfit(x[ok], y[ok], 1)
    r = np.where(ok, y - np.polyval(coef, x), np.nan)
    return (r - np.nanmean(r)) / np.nanstd(r)


def design(tok: Tokenizer, n: int) -> np.ndarray:
    c = counts(tok, "text")
    cols = []
    for t in TEACHERS:
        v = np.zeros(n)
        for i, k in c[t].items():
            if i < n:
                v[i] = k
        cols.append(np.log1p(v))
    pooled = np.log1p(np.expm1(np.stack(cols)).sum(0))
    return np.column_stack([*cols, pooled, np.ones(n)])


def tstats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    s2 = resid @ resid / (len(y) - x.shape[1])
    se = np.sqrt(np.diag(np.linalg.pinv(x.T @ x)) * s2)
    return {t: float(beta[i] / se[i]) for i, t in enumerate(TEACHERS)}


def main(siblings: dict[str, list[str]]) -> None:
    """siblings: base repo -> extra (private) student ids on that base."""
    by_base: dict = {}
    for sid, (base, name) in STUDENTS.items():
        by_base.setdefault((base, name), []).append(sid)
    for repo, extra in siblings.items():
        for key in by_base:
            if key[0][0] == repo:
                by_base[key] += [s for s in extra if s not in by_base[key]]
    pos = {"plain": [], "contrast": []}
    neg = {"plain": [], "contrast": []}
    for (base, name), sids in by_base.items():
        tok = Tokenizer.from_str(st.read(base[0], base[1], "tokenizer.json").decode())
        res = {}
        for s in sids:
            dn, bn = row_edit(base, s, name)
            if dn.max() > 0:
                res[s] = residual(dn, bn)
        x = design(tok, len(next(iter(res.values()))))
        for s in sids:
            if s not in res or s not in STUDENTS:
                continue
            others = [res[o] for o in res if o != s]
            u = used(s)
            for mode in ("plain", "contrast"):
                if mode == "contrast" and not others:
                    continue
                y = res[s] - (np.nanmean(others, axis=0) if mode == "contrast" else 0)
                sc = tstats(x, y)
                order = sorted(sc, key=lambda t: -sc[t])
                pos[mode] += [sc[t] for t in u]
                neg[mode] += [sc[t] for t in TEACHERS if t not in u]
                print(
                    f"{s[:6]} {mode:8s} sibs {len(others)} used ranks "
                    f"{ {t: order.index(t) + 1 for t in u} } | "
                    + " ".join(f"{t}:{sc[t]:+.1f}" for t in order),
                    flush=True,
                )
    for mode in pos:
        if pos[mode]:
            print(f"AUC {mode}: {auc(pos[mode], neg[mode]):.3f}", flush=True)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
