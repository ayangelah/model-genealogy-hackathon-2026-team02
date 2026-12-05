"""Scoring and call conditions 1-3 of predictions_rule.md (v2).

Condition 4 (the pretrained -> it control) and the special cases need several
edits at once and are applied in run.py.
"""

import numpy as np

BOOT, PERM = 1000, 200


def _centre(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x - x.mean(0)


def pulls(base: np.ndarray, teachers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """K_T = G_T' B: teacher T's first-order pull on the base rows.

    G_T' is T's Gram made trace-free with the base's own (trace-free) Gram
    projected out. Every term is an N x d or d x d_T product.
    """
    b = _centre(base)
    n = len(b)
    tr_b = float(np.sum(b * b))
    btb = b.T @ b
    gb_b = b @ btb - (tr_b / n) * b  # G_B0 B
    gb_sq = float(np.sum(btb * btb)) - tr_b**2 / n  # ||G_B0||^2
    out = {}
    for k, raw in teachers.items():
        t = _centre(raw)
        tb = t.T @ b
        tr_t = float(np.sum(t * t))
        beta = (float(np.sum(tb * tb)) - tr_t * tr_b / n) / gb_sq
        out[k] = t @ tb - (tr_t / n) * b - beta * gb_b
    return out


def terms(base: np.ndarray, other: np.ndarray, k: dict[str, np.ndarray]) -> np.ndarray:
    """Per-token terms c_T[t] (teachers x tokens); rows sum to score_T."""
    d = _centre(other) - _centre(base)
    nd = np.linalg.norm(d)
    if nd == 0:
        raise ZeroDivisionError("zero edit")
    return np.stack(
        [np.sum(d * kt, axis=1) / (nd * np.linalg.norm(kt)) for kt in k.values()]
    )


def call(base: np.ndarray, other: np.ndarray, k: dict[str, np.ndarray]) -> dict:
    keys = list(k)
    try:
        c = terms(base, other, k)
    except ZeroDivisionError:
        return {"call": None, "reason": "undefined: zero edit"}
    sc = c.sum(1)
    top = int(np.argmax(sc))
    rng = np.random.default_rng(0)
    n = c.shape[1]
    boot_tops = np.array(
        [np.argmax(c[:, rng.integers(0, n, n)].sum(1)) for _ in range(BOOT)]
    )
    frac = np.bincount(boot_tops, minlength=len(keys)) / BOOT
    d = _centre(other) - _centre(base)
    nd = np.linalg.norm(d)
    kt = k[keys[top]] / np.linalg.norm(k[keys[top]])
    rng = np.random.default_rng(0)
    null = np.array([np.sum(d[rng.permutation(n)] * kt) / nd for _ in range(PERM)])
    z = (sc[top] - null.mean()) / null.std()
    others = [i for i in np.argsort(-frac) if i != top]
    runner = int(others[0]) if frac[top] < 0.99 else None
    ok = sc[top] > 0 and frac[top] >= 0.99 and z >= 3
    return {
        "call": keys[top] if ok else None,
        "top": keys[top],
        "boot_top_frac": float(frac[top]),
        "runner_up": keys[runner] if runner is not None else None,
        "runner_up_frac": float(frac[runner]) if runner is not None else None,
        "perm_z": float(z),
        "scores": dict(zip(keys, map(float, sc))),
        "reason": "called" if ok else "too weak to call",
        "conditions": {
            "positive": bool(sc[top] > 0),
            "boot": bool(frac[top] >= 0.99),
            "perm": bool(z >= 3),
        },
    }
