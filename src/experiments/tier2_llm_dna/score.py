"""Score teachers from LLM-DNA style functional fingerprints (numpy only).

usage: score.py CAPS.json OUT.json EMB.npz [EMB.npz ...] [--variant centred+twin]
       [--slope A] [--only CAP ...] [--private] [--check]
CAPS.json maps pid -> capability (from prompts_{pilot,agentic}.jsonl). EMB.npz come
from embed.py. Per student, base and capability, over prompts that student, base and
teacher all answered: shift_p = x_student(p) - x_base(p); the teacher direction is
x_t(p) minus the mean of the teachers that answered p (centred) or x_t(p) - x_base(p)
(raw). The score is the cosine between the concatenated shift and teacher direction
(llm-dna's concat aggregation without the random projection, which is a linear
sketch and only adds noise). x are L2-normalised bge answer embeddings.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import CAPS, LABELS, NO_TEXT, TEACHERS  # noqa: E402

GPTOSS = {"397bf05a", "5ea7dcfd", "base_gptoss"}
REASONING_TEACHERS = ("large", "beam", "inkling", "muse", "ergo", "nemotron")
# private students in the shared cache -> base label (de732cc1 is weight-identical
# to the uncached Apertus base, so it stands in for it)
PRIVATE = {
    "13b7febb": ("henryac/13b7febb4f864556abf06fe96be0337b", "base_gemma"),
    "7713b7e2": ("henryac/7713b7e2e6234a7d82ce15a9bfdc0ebe", "base_gemma"),
    "62760775": ("henryac/62760775f5be47ff9b7260a2b416f64f", "de732cc1"),
    "7bfc4833": ("henryac/7bfc4833f84e4fb8addb63953ddf5da2", "de732cc1"),
    "9bce30de": ("henryac/9bce30de9e4545eb98eab066ff815a1e", "de732cc1"),
    "f4d6b90b": ("henryac/f4d6b90b15c848ebab809073cc85eb4b", "de732cc1"),
}
GATED = {"de732cc1": "henryac/de732cc1b66d4e2388c9749966b3ca4f"}
# private students generated later (pilot set only, so agentic stays at the prior).
# They are scored on the scale frozen from the students above, so adding them does
# not change any earlier row.
LATE = {
    "base_gemma12": """fcc75b6a7add4ce382ed35ae1467726b 7bb2dbb1e1cf4ee3b650eb6e0ea314db
        e1242b3c7c2848a585d7f5947df601e5 db5bb7dbf9144034aa6372bb71245ca5
        fa705e297d184c4aa4e08a8762085348 3ebcc2a7150642e59fc8de8fb4899c5a
        5ca812ab51554e51bcfcc55f2cda84fd b38a459a64f5404f8181c2aaf07b7ae3
        c65c6abfa7034bc6a3cdd54063182d64 c6777ca8f4c040c7bf97eff9eca00686
        5ba3ff6b56e74d92b45fc26ecee9eb7d c7d39256414045558c88b4d9f58b274b
        536a635ea3a345529e6851fe09a54b20 81ae97f236224317b40b0e07a82a144c
        9c7723b2e4a341e0b270f06d1644b1f0 7d6c3686b7204532bfb44a09662816af
        9870ba1ae19141fd9f5307925d661a02 a39835e0e05b40f2bf01ce66fd574415
        038c3edbd43d4ae884748f31131f0254""",
    "base_gemma": """bf24beec054b450aace4c84258ff9c56 f1a05bbd24a94c7697cc9724f8d875de
        379dbc2a7ba14981b65ff07e023add7c""",
    "base_gptoss": """9e85d3ecceea4a52a41c4309646a33c6 d137271224964f4cacc575ed82ba82e7
        4664657db8f34f91801b8bcd2387c8b6""",
}
PRIVATE_LATE = {
    h[:8]: (f"henryac/{h}", base) for base, ids in LATE.items() for h in ids.split()
}
GPTOSS |= {h[:8] for h in LATE["base_gptoss"].split()}
PRIOR, LO, HI = 0.22, 0.02, 0.9


def load(paths):
    X = defaultdict(lambda: defaultdict(dict))  # label -> kind -> pid -> unit vec
    for p in paths:
        z = np.load(p, allow_pickle=True)
        v = z["vecs"] / np.linalg.norm(z["vecs"], axis=1, keepdims=True)
        for k, x in zip(z["keys"], v):
            lab, pid, kind = str(k).split("|")
            X[lab][kind][pid] = x
    return X


def views(X, lab):
    """kind -> pid -> vec; gpt-oss 'ans' keeps true finals only."""
    if lab not in GPTOSS:
        return dict(X[lab])
    rsn = X[lab]["rsn"]
    ans = {
        p: x for p, x in X[lab]["ans"].items() if p not in rsn or x @ rsn[p] < 0.9999
    }
    return {"ans": ans, "rsn": rsn}


def cell_scores(S, B, T, pids, variant):
    """teacher -> cosine for one student/base/capability over shared pids."""
    out = {}
    for t, Tt in T.items():
        num = ns = nd = 0.0
        for p in pids:
            if p not in S or p not in B or p not in Tt:
                continue
            avail = [T[u][p] for u in T if p in T[u]]
            if len(avail) < 4:
                continue
            sh = S[p] - B[p]
            d = Tt[p] - (B[p] if variant == "raw" else np.mean(avail, axis=0))
            num += sh @ d
            ns += sh @ sh
            nd += d @ d
        if ns > 1e-9 and nd > 0:
            out[t] = num / np.sqrt(ns * nd)
    return out


def identical(X, a, b):
    A, B = X[a]["ans"], X[b]["ans"]
    common = [p for p in A if p in B]
    same = sum(A[p] @ B[p] > 0.9999 for p in common)
    return bool(common) and same >= 0.95 * len(common)


def raw_scores(V, caps, students, variant, keep=lambda pids: pids):
    """(label, cap, kind) -> teacher -> cosine; keep() subsets each pid list."""
    R = {}
    for lab, ref in students.items():
        for kind in V[lab]:
            teachers = TEACHERS if kind == "ans" else REASONING_TEACHERS
            T = {t: V[f"teacher_{t}"][kind] for t in teachers}
            for c in CAPS:
                pids = keep(sorted(p for p in caps if caps[p] == c))
                sc = cell_scores(V[lab][kind], V[ref].get(kind, {}), T, pids, variant)
                if sc:
                    R[(lab, c, kind)] = sc
    return R


def standardise(R, labs, scale_labs):
    """label -> cap -> teacher -> score in per-capability sd units, cell-centred.

    Each capability uses only its own probes and its own sd, taken over the cells
    of scale_labs. gpt-oss: reasoning-trace
    evidence where the teacher has traces, else finals. A cell without base evidence
    (gpt-oss agentic: the base produced no agentic answers) stays empty (prior).
    """
    sd = {
        c: np.concatenate(
            [list(v.values()) for k, v in R.items() if k[1] == c and k[0] in scale_labs]
        ).std()
        for c in CAPS
    }
    U = {}
    for lab in labs:
        U[lab] = {}
        for c in CAPS:
            u = {t: s / sd[c] for t, s in R.get((lab, c, "ans"), {}).items()}
            u |= {t: s / sd[c] for t, s in R.get((lab, c, "rsn"), {}).items()}
            m = np.mean(list(u.values())) if u else 0.0
            U[lab][c] = {t: v - m for t, v in u.items()}
    return U


def check(V, caps, refs):
    """Key-free diagnostics: split-half reliability and a spiked pseudo-student."""
    halves = [
        raw_scores(V, caps, refs, "centred", lambda p, h=h: p[h::2]) for h in (0, 1)
    ]
    for lab in refs:
        rs = []
        for c in CAPS:
            for kind in V[lab]:
                a, b = (H.get((lab, c, kind), {}) for H in halves)
                ts = [t for t in a if t in b]
                if len(ts) > 2:
                    rs.append(np.corrcoef([a[t] for t in ts], [b[t] for t in ts])[0, 1])
        print(f"split-half r {lab}: {np.mean(rs):+.2f} over {len(rs)} cells")
    rng = np.random.default_rng(0)
    hits = n = 0
    for base in sorted({refs[lab] for lab in refs}):
        for t in TEACHERS:
            Tt = V[f"teacher_{t}"]["ans"]
            fake = dict(V[base]["ans"])
            pids = [p for p in fake if p in Tt]
            for p in rng.choice(pids, int(0.3 * len(pids)), replace=False):
                fake[p] = Tt[p]
            V["spike"] = {"ans": fake}
            R = raw_scores(V, caps, {"spike": base}, "centred")
            for c in CAPS:
                sc = R.get(("spike", c, "ans"))
                if sc:
                    hits += max(sc, key=sc.get) == t
                    n += 1
    print(f"spiked pseudo-students (30% teacher answers): top-1 {hits}/{n}")


def to_prob(u, slope):
    logit = (
        np.log(PRIOR / (1 - PRIOR))
        + slope * np.clip(u, 0, 3)
        - 0.3 * slope * np.clip(-u, 0, 3)
    )
    return float(np.clip(1 / (1 + np.exp(-logit)), LO, HI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caps", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("emb", nargs="+", type=Path)
    ap.add_argument(
        "--variant",
        default="centred",
        help="centred, twin, raw or double, or several joined by + (averaged)",
    )
    ap.add_argument("--slope", type=float, default=0.5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--private", action="store_true", help="write private rows only")
    ap.add_argument(
        "--only", nargs="+", choices=CAPS, help="other capabilities get the prior"
    )
    a = ap.parse_args()
    caps = json.loads(a.caps.read_text())
    X = load(a.emb)
    students = {lab: v for lab, v in LABELS.items() if v[1]}
    students |= {lab: v for lab, v in PRIVATE.items() if lab in X}
    scale_labs = set(students)
    students |= {lab: v for lab, v in PRIVATE_LATE.items() if lab in X}
    gate = {lab for lab, (_, b) in students.items() if identical(X, lab, b)}
    V = {lab: views(X, lab) for lab in X}
    live = {lab: b for lab, (_, b) in students.items() if lab not in gate}
    # twin = mean of the other trained siblings of the same base
    twin_of = {}
    for lab, b in live.items():
        others = [s for s in live if s != lab and live[s] == b]
        if others:
            twin_of[lab] = f"twin_{lab}"
            V[twin_of[lab]] = {
                kind: {
                    p: np.mean([V[s][kind][p] for s in others], axis=0)
                    for p in set.intersection(*(set(V[s][kind]) for s in others))
                }
                for kind in V[lab]
            }
    if a.check:
        check(V, caps, live)
    Us = []
    for variant in a.variant.split("+"):
        refs = twin_of if variant == "twin" else live
        kind = "raw" if variant == "raw" else "centred"
        U = standardise(raw_scores(V, caps, refs, kind), list(refs), scale_labs)
        if variant == "double":  # remove each teacher's mean pull across students
            for c in CAPS:
                for t in TEACHERS:
                    m = np.mean([U[lab][c].get(t, 0) for lab in U])
                    for lab in U:
                        if t in U[lab][c]:
                            U[lab][c][t] -= m
        Us.append(U)
    preds = {}
    for lab, (sid, _) in students.items():
        if lab in gate:
            preds[sid] = {c: dict.fromkeys(TEACHERS, LO) for c in CAPS}
            continue
        have = [U[lab] for U in Us if lab in U]
        u = {
            c: {t: np.mean([h[c].get(t, 0.0) for h in have]) for t in TEACHERS}
            for c in CAPS
        }
        preds[sid] = {
            c: {
                t: to_prob(u[c][t], a.slope) if a.only is None or c in a.only else PRIOR
                for t in TEACHERS
            }
            for c in CAPS
        }
        top = {c: max(u[c], key=u[c].get) for c in CAPS}
        print(lab, " ".join(f"{c}:{top[c]}({u[c][top[c]]:+.1f})" for c in CAPS))
    for sid in NO_TEXT:
        preds[sid] = {c: dict.fromkeys(TEACHERS, PRIOR) for c in CAPS}
    for sid in GATED.values():
        preds[sid] = {c: dict.fromkeys(TEACHERS, LO) for c in CAPS}
    if a.private:
        private = {v[0] for v in (PRIVATE | PRIVATE_LATE).values()} | set(
            GATED.values()
        )
        preds = {sid: v for sid, v in preds.items() if sid in private}
    a.out.write_text(
        json.dumps({"method": "llm_dna", "students": preds}, indent=1) + "\n"
    )
    print("gated:", sorted(gate), "wrote", len(preds), "students")


if __name__ == "__main__":
    main()
