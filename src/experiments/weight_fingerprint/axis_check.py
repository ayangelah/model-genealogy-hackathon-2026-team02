"""Exploratory, run after v3 was frozen: is the v3 signal one shared axis?

Prints per family the contrast/common overlap, each edit's teacher ordering, the
spread of the eight pulls, and how much edit energy sits in a few hidden columns.
Output: axis_check_results.txt. Run on the server from this folder.
"""

import numpy as np
import run_v3 as r
from rows import rows

EDITS = ("common", "contrast", "contrast-perp", "a", "b")


def c(x: np.ndarray) -> np.ndarray:
    return x - x.mean(0)


def cos(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(x * y) / np.linalg.norm(x) / np.linalg.norm(y))


def main() -> None:
    for fam, (bid, name, vocab, (sa, sb)) in r.FAMILIES.items():
        base = rows(*bid, name, vocab) * r.gain(*bid, "norm.weight")
        a, b = (
            rows(*r.student(s), name, vocab) * r.gain(*r.student(s), "norm.weight")
            for s in (sa, sb)
        )
        k = r.pulls(base)
        da, db = c(a) - c(base), c(b) - c(base)
        common, con = (da + db) / 2, (da - db) / 2
        ratio = np.linalg.norm(con) / np.linalg.norm(common)
        print(f"== {fam}: cos(contrast, common) {cos(con, common):+.3f}", end="")
        print(f"  |con|/|common| {ratio:.3f}", flush=True)
        u = common / np.linalg.norm(common)
        perp = con - np.sum(con * u) * u
        for lab, d in zip(EDITS, (common, con, perp, da, db)):
            s = {t: cos(d, k[t]) for t in k}
            order = sorted(s, key=lambda t: -s[t])
            print(f"  {lab:14s}", " ".join(f"{t}:{s[t]:+.4f}" for t in order))
        m = np.array([[cos(k[x], k[y]) for y in k] for x in k])
        ev = np.sort(np.linalg.eigvalsh(m))[::-1]
        off = float(m[~np.eye(len(k), dtype=bool)].min())
        print("  pull-cos eig share", np.round(ev / ev.sum(), 3)[:4], end="")
        print(f"  min offdiag {off:.3f}")
        col = np.sort(np.sum(da**2, axis=0))[::-1]
        share = col[:5].sum() / col.sum(), col[:50].sum() / col.sum()
        print(f"  edit energy in top 5/50 hidden columns: {share[0]:.3f}/", end="")
        print(f"{share[1]:.3f} of {len(col)}", flush=True)


if __name__ == "__main__":
    main()
