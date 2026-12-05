"""Method F, step 2: confusion-corrected teacher mixtures and presence probabilities.

For each classifier source (A = TF-IDF answer, A reasoning trace for gpt-oss, B = PoS
templates, B words) and capability, a label's mean teacher-probability vector q is
modelled as C^T pi, where C[true][pred] is the row-normalised out-of-fold confusion on
teacher text (LLMSurgeon-style mixture correction). pi is solved by projected gradient
under pi >= 0, sum(pi) <= 1, for the student and for its base, and the evidence is
delta = pi_student - pi_base. A paired prompt bootstrap plus a resample of each C row
gives sd(delta). "soft" pairs mean probabilities with the soft confusion, "hard" pairs
argmax frequencies with the count confusion.

--model component instead treats the base as one more mixture component:
q_s = C^T pi + (1 - sum pi) q_b, so pi is the share of student text explained by each
teacher beyond the base (non-negative by construction).

Usage (local; vectors.json copied from work/mixture on the server):
  uv run python mixture.py vectors.json out.json [--variant soft|hard]
      [--model subtract|component] [--detail detail.json]
"""

import argparse
import json

import numpy as np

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
STUDENTS = {  # label -> (submission id, base label)
    "1332faaf": ("henryac/1332faafd21c4f19a6ed208fd74dd9dd", "base_gemma12"),
    "378bfb1c": ("henryac/378bfb1c096146f58c5224584dffc505", "base_gemma12"),
    "d0f25bd6": ("henryac/d0f25bd646a345d3823c4b1b238c7103", "base_gemma12"),
    "f1321ca9": ("henryac/f1321ca9de0140ae86ae18a27c821e39", "base_gemma"),
    "fc7a68f0": ("henryac/fc7a68f0c333419bad1899a077b74179", "base_gemma"),
    "d3b3835d": ("henryac/d3b3835d3dc148b9a89afae76e9b559a", "base_gemma"),
    "397bf05a": ("henryac/397bf05a05d141c2a3460640ebe2f226", "base_gptoss"),
    "5ea7dcfd": ("henryac/5ea7dcfd35dc4b9d82f3d8a801486928", "base_gptoss"),
}
IDENTICAL = {"1332faaf", "f1321ca9"}  # byte-identical to base (methods A, C, E)
NO_TEXT = "henryac/fe289b95ac2a4133860f62031ced63dd"
GPTOSS = {"397bf05a", "5ea7dcfd"}

PRIOR, PRIOR_NO_TEXT, FLOOR = 0.28, 0.22, 0.02
P_MAX, P_MIN = 0.75, 0.18  # downward moves stay small: deltas are near zero-sum
FULL = 0.25  # corrected mixture shift that reaches P_MAX
MIN_RECALL = 0.15  # a teacher the classifier almost never recovers is unidentified
MIN_PROMPTS = 10
N_BOOT = 300


def project(v):
    """Euclidean projection onto {x >= 0, sum(x) <= 1}."""
    x = np.clip(v, 0, None)
    if x.sum() <= 1:
        return x
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.clip(v - css[k] / (k + 1), 0, None)


def solve(M, y, iters=3000):
    """min ||M pi - y||^2 s.t. pi >= 0, sum(pi) <= 1 (FISTA)."""
    step = 1 / (np.linalg.norm(M, 2) ** 2 + 1e-12)
    x = z = np.full(M.shape[1], 1 / M.shape[1])
    t = 1.0
    for _ in range(iters):
        xn = project(z - step * M.T @ (M @ z - y))
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x)
        done = np.abs(xn - x).max() < 1e-7
        x, t = xn, tn
        if done:
            break
    return x


def evidence(src, cap, label, base, variant, model, rng):
    """delta, sd per class of source/cap; None if too few common prompts."""
    d = src[cap]
    probs = d["probs"]
    s, b = probs.get(label, {}), probs.get(base, {})
    com = sorted(set(s) & set(b))
    if len(com) < MIN_PROMPTS:
        return None
    S, Bm = np.array([s[p] for p in com]), np.array([b[p] for p in com])
    k = S.shape[1]
    if variant == "hard":
        S, Bm = np.eye(k)[S.argmax(1)], np.eye(k)[Bm.argmax(1)]
        counts = np.array(d["hard"], float)
    else:
        counts = np.array(d["soft"]) * np.array(d["hard"]).sum(1, keepdims=True)
    n_row = counts.sum(1)

    def fit(C, qs, qb):
        if model == "component":
            return solve(C.T - qb[:, None], qs - qb)
        return solve(C.T, qs) - solve(C.T, qb)

    C0 = counts / n_row[:, None]
    delta = fit(C0, S.mean(0), Bm.mean(0))
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(com), len(com))
        if variant == "hard":
            Cb = np.array([rng.multinomial(int(n), r) for n, r in zip(n_row, C0)])
            Cb = Cb.astype(float)
        else:
            Cb = np.array([rng.dirichlet(r * n + 1e-3) for n, r in zip(n_row, C0)])
        Cb /= Cb.sum(1, keepdims=True)
        boots.append(fit(Cb, S[idx].mean(0), Bm[idx].mean(0)))
    sd = np.std(boots, 0) + 1e-4
    recall = np.diag(np.array(d["hard"], float)) / n_row
    return {
        t: (float(delta[i]), float(sd[i]))
        for i, t in enumerate(d["classes"])
        if recall[i] >= MIN_RECALL
    }


def combine(cells):
    """Inverse-variance mean of deltas; sd as if the sources were fully correlated."""
    if not cells:
        return None
    w = np.array([1 / sd**2 for _, sd in cells])
    dl = np.array([dv for dv, _ in cells])
    sd = np.array([sd for _, sd in cells])
    return float(w @ dl / w.sum()), float(w @ sd / w.sum())


def to_prob(delta, sd):
    z = delta / sd
    e = np.clip(delta / FULL, -1, 1) * np.clip((abs(z) - 1) / 2, 0, 1)
    if e >= 0:
        return PRIOR + (P_MAX - PRIOR) * e
    return PRIOR + (PRIOR - P_MIN) * e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors")
    ap.add_argument("out")
    ap.add_argument("--variant", default="soft", choices=["soft", "hard"])
    ap.add_argument("--model", default="subtract", choices=["subtract", "component"])
    ap.add_argument("--detail")
    a = ap.parse_args()
    V = json.load(open(a.vectors))
    rng = np.random.default_rng(0)

    detail, preds = {}, {}
    for label, (sid, base) in STUDENTS.items():
        if label in IDENTICAL:
            preds[sid] = {c: dict.fromkeys(TEACHERS, FLOOR) for c in CAPS}
            continue
        preds[sid] = {}
        for c in CAPS:
            ev = {}
            for name in ("A_answer", "A_reasoning", "B_pos", "B_words"):
                if name == "A_reasoning" and label not in GPTOSS:
                    continue
                r = evidence(V[name], c, label, base, a.variant, a.model, rng)
                if r is not None:
                    ev[name] = r
            # A-based: the reasoning-trace classifier (gpt-oss, 6 teachers) replaces
            # the answer classifier where it has the teacher, as in method A.
            a_ev = dict(ev.get("A_answer", {}))
            a_ev.update(ev.get("A_reasoning", {}))
            cell = {}
            for t in TEACHERS:
                parts = [x[t] for x in (a_ev, ev.get("B_pos", {})) if t in x]
                comb = combine(parts)
                cell[t] = round(to_prob(*comb), 4) if comb else PRIOR
                detail.setdefault(label, {}).setdefault(c, {})[t] = {
                    "A": a_ev.get(t),
                    "B_pos": ev.get("B_pos", {}).get(t),
                    "B_words": ev.get("B_words", {}).get(t),
                    "comb": comb,
                    "p": cell[t],
                }
            preds[sid][c] = cell
    preds[NO_TEXT] = {c: dict.fromkeys(TEACHERS, PRIOR_NO_TEXT) for c in CAPS}
    json.dump({"method": "mixture", "students": preds}, open(a.out, "w"), indent=1)
    if a.detail:
        json.dump(detail, open(a.detail, "w"), indent=1)


if __name__ == "__main__":
    main()
