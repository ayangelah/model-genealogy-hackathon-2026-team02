"""Method E: pairwise discriminator test (Bounded Behavioral Indistinguishability).

For every model M (student or base), teacher T and capability c, train a logistic
regression on TF-IDF word + char n-grams and a few format features to tell M's
responses from T's on the same prompts, and measure grouped-by-prompt held-out AUC.
Evidence that T taught student S on c: d = AUC(base, T) - AUC(S, T), i.e. S became
harder to tell apart from T than its base is. See README.md for the probability map.

usage (server, own venv with scikit-learn):
  venv/bin/python run.py --out <work dir> [--pred predictions/discriminator.json]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/experiments/tier01"))
from corpus import (  # noqa: E402
    CAPS,
    LABELS,
    NO_TEXT,
    TEACHERS,
    model_texts,
    prompts,
    teacher_texts,
)

# truncate every response: Gemma was capped at 400 new tokens, teachers at 2000
MAXCH = 1500
FOLDS, REPEATS, BOOT = 5, 3, 300
MIN_PIDS = 20  # a cell with fewer shared prompts falls back to the pooled estimate
FEATS = ("word", "char", "style")  # feature blocks; run_ablation.py varies these
PRIOR, FLOOR, K = 0.22, 0.02, 0.5
# student-vs-base AUC is 0.50 for untouched students and >= 0.72 for the rest
GATE_LO, GATE_HI = 0.55, 0.70


def answer(rec: dict) -> str:
    """Final answer text; for gpt-oss the final channel, "" if it never reached one
    (tool-call endings, truncated analysis), so those prompts are dropped."""
    raw = rec.get("raw") or ""
    if "<|channel|>" in raw:
        if "<|channel|>final<|message|>" not in raw:
            return ""
        tail = raw.rsplit("<|channel|>final<|message|>", 1)[1]
        return re.sub(r"<\|(return|call|end)\|>\s*$", "", tail).strip()
    return rec["text"].strip()


def style(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        lines = t.splitlines() or [""]
        words = t.split() or [""]
        n = max(len(t), 1)
        rows.append(
            [
                np.log1p(len(t)),
                np.log1p(len(lines)),
                sum(ln.lstrip().startswith(("-", "*", "•")) for ln in lines)
                / len(lines),
                sum(bool(re.match(r"\s*\d+[.)]", ln)) for ln in lines) / len(lines),
                sum(ln.lstrip().startswith("#") for ln in lines) / len(lines),
                t.count("**") / n * 100,
                t.count("$") / n * 100,
                t.count("\\") / n * 100,
                t.count("```") / n * 100,
                sum(c.isdigit() for c in t) / n,
                sum(c.isupper() for c in t) / n,
                sum(ord(c) > 127 for c in t) / n,
                np.mean([len(w) for w in words]),
                len(words) / max(len(re.findall(r"[.!?](\s|$)", t)), 1),
                float(t.lstrip().startswith("{")),
                t.count("\n\n") / n * 100,
            ]
        )
    return np.array(rows)


def oof_scores(
    texts: list[str], y: np.ndarray, groups: np.ndarray, seed: int
) -> np.ndarray:
    """Out-of-fold P(class 1), averaged over REPEATS shuffled grouped K-fold splits."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    out = np.zeros(len(y))
    for _ in range(REPEATS):
        fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % FOLDS))
        folds = np.array([fold_of[g] for g in groups])
        for f in range(FOLDS):
            tr, te = folds != f, folds == f
            if not te.any():
                continue
            tr_t = [texts[i] for i in np.where(tr)[0]]
            te_t = [texts[i] for i in np.where(te)[0]]
            wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            cv = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True,
                max_features=50000,
            )
            sc = StandardScaler()
            xtr, xte = [], []
            if "word" in FEATS:
                xtr.append(wv.fit_transform(tr_t))
                xte.append(wv.transform(te_t))
            if "char" in FEATS:
                xtr.append(cv.fit_transform(tr_t))
                xte.append(cv.transform(te_t))
            if "style" in FEATS:
                xtr.append(csr_matrix(sc.fit_transform(style(tr_t)) * 0.3))
                xte.append(csr_matrix(sc.transform(style(te_t)) * 0.3))
            xtr, xte = hstack(xtr).tocsr(), hstack(xte).tocsr()
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(xtr, y[tr])
            out[te] += clf.predict_proba(xte)[:, 1]
    return out / REPEATS


def pair(a: dict[str, str], b: dict[str, str], pids: list[str], seed: int) -> dict:
    """Held-out discriminability of a (label 1) vs b (label 0) on the shared pids."""
    pids = sorted(p for p in pids if p in a and p in b)
    if len(pids) < 8:
        return {"n": len(pids)}
    texts = [a[p] for p in pids] + [b[p] for p in pids]
    y = np.r_[np.ones(len(pids)), np.zeros(len(pids))]
    groups = np.r_[np.arange(len(pids)), np.arange(len(pids))]
    s = oof_scores(texts, y, groups, seed)
    return {
        "n": len(pids),
        "pids": pids,
        "sa": s[: len(pids)].tolist(),
        "sb": s[len(pids) :].tolist(),
        "auc": roc_auc_score(y, s),
    }


def auc_of(cell: dict, idx: np.ndarray) -> float:
    sa, sb = np.asarray(cell["sa"])[idx], np.asarray(cell["sb"])[idx]
    return roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(len(sb))], np.r_[sa, sb])


def boot_diff(base: dict, stud: dict, rng) -> tuple[float, float, float, float]:
    """d = AUC(base,T) - AUC(student,T) on shared pids, paired prompt bootstrap."""
    idx = np.arange(base["n"])  # both cells were trained on the same pid list
    d0 = base["auc"] - stud["auc"]
    ds = []
    for _ in range(BOOT):
        r = rng.choice(idx, len(idx))
        ds.append(auc_of(base, r) - auc_of(stud, r))
    lo, hi = np.percentile(ds, [5, 95])
    return d0, float(np.std(ds)), float(lo), float(hi)


def cap_pids(P: dict, scope: str) -> list[str]:
    """Prompts of one capability; "pooled" is all, "pilot" all but agentic."""
    keep = {"pooled": CAPS, "pilot": ("reasoning", "math", "IF")}.get(scope, (scope,))
    return [p for p, r in P.items() if r["capability"] in keep]


def category(r: dict) -> str:
    if r["capability"] == "agentic":
        return "agentic:" + (
            "perturbed" if r["category"].startswith("perturbed") else r["category"]
        )
    return r["source"].split(" (")[0].split(" test")[0].split("-1")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred")
    ap.add_argument("--jobs", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    P = prompts()
    T = {
        t: {p: r["text"].strip()[:MAXCH] for p, r in d.items()}
        for t, d in teacher_texts().items()
    }
    M = {
        lab: {p: answer(r)[:MAXCH] for p, r in d.items() if answer(r)}
        for lab, d in model_texts().items()
    }
    students = [lab for lab, (_, base) in LABELS.items() if base]
    scopes = list(CAPS) + ["pooled", "pilot"]

    # 1) student-vs-teacher and base-vs-teacher on identical prompts (those all
    #    three answered), plus student-vs-base
    jobs = []
    for s in students:
        base = LABELS[s][1]
        for sc in scopes:
            pids = cap_pids(P, sc)
            jobs.append(((s, "BASE", sc), M[s], M[base], pids))
            for t in TEACHERS:
                both = [p for p in pids if p in M[s] and p in M[base]]
                jobs.append(((s, t, sc), M[s], T[t], both))
                jobs.append(((s, "base:" + t, sc), M[base], T[t], both))
    # 2) teacher-vs-teacher discriminability per probe category
    cats = sorted({category(r) for r in P.values()})
    for c in cats:
        pids = [p for p, r in P.items() if category(r) == c]
        jobs += [
            (("TT", f"{a}|{b}", c), T[a], T[b], pids)
            for i, a in enumerate(TEACHERS)
            for b in TEACHERS[i + 1 :]
        ]
    res = Parallel(n_jobs=args.jobs)(
        delayed(pair)(a, b, pids, i) for i, (_, a, b, pids) in enumerate(jobs)
    )
    cells = {k: r for (k, *_), r in zip(jobs, res)}

    rng = np.random.default_rng(0)
    rows = []  # per student x scope x teacher
    for s in students:
        for sc in scopes:
            sb = cells[(s, "BASE", sc)]
            for t in TEACHERS:
                b, st = cells[(s, "base:" + t, sc)], cells[(s, t, sc)]
                ok = "auc" in st and st["n"] >= MIN_PIDS
                d, sd, lo, hi = boot_diff(b, st, rng) if ok else (np.nan,) * 4
                rows.append(
                    {
                        "student": s,
                        "scope": sc,
                        "teacher": t,
                        "auc_base": b.get("auc"),
                        "auc_student": st.get("auc"),
                        "d": d,
                        "d_sd": sd,
                        "d_lo90": lo,
                        "d_hi90": hi,
                        "auc_sb": sb.get("auc"),
                        "n": st.get("n"),
                    }
                )
    tt = [
        {"pair": k[1], "category": k[2], "auc": r.get("auc"), "n": r["n"]}
        for k, r in cells.items()
        if k[0] == "TT"
    ]
    (out / "cells.json").write_text(
        json.dumps({"rows": rows, "teacher_pairs": tt}, indent=1)
    )

    # teacher-vs-teacher table: mean / min pairwise AUC per category
    lines = [
        "| category | n prompts (min-max over pairs) | mean pairwise AUC "
        "| min pairwise AUC "
        "| hardest pair |",
        "|---|---|---|---|---|",
    ]
    for c in cats:
        r = [x for x in tt if x["category"] == c and x["auc"] is not None]
        lo = min(r, key=lambda x: x["auc"])
        mean = np.mean([x["auc"] for x in r])
        n = [x["n"] for x in r]
        lines.append(
            f"| {c} | {min(n)}-{max(n)} | {mean:.3f} | {lo['auc']:.3f} | {lo['pair']} |"
        )
    (out / "teacher_pairs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.pred:
        write_pred(rows, Path(args.pred), out)


def shrunk(get: dict, s: str, cap: str, t: str) -> tuple[float, float]:
    """Capability d shrunk halfway to the pilot-pool d (pilot alone if the cell is
    empty). The pool leaves out agentic: there every student is further from every
    teacher than its base is (d about -0.2 for all), which drags a pool down."""
    c, p = get[(s, cap, t)], get[(s, "pilot", t)]
    if np.isnan(c["d"]):
        return p["d"], p["d_sd"]
    return 0.5 * (c["d"] + p["d"]), 0.5 * (c["d_sd"] + p["d_sd"])


def write_pred(rows: list[dict], path: Path, out: Path):
    """Map d to presence probabilities; see README.md."""
    get = {(r["student"], r["scope"], r["teacher"]): r for r in rows}
    preds, report = {}, []
    for s, (sid, base) in LABELS.items():
        if not base:
            continue
        preds[sid] = {}
        pooled_sb = get[(s, "pooled", TEACHERS[0])]["auc_sb"]
        for cap in CAPS:
            cap_sb = get[(s, cap, TEACHERS[0])]["auc_sb"]
            sb = pooled_sb if cap_sb is None else 0.5 * (cap_sb + pooled_sb)
            gate = float(np.clip((sb - GATE_LO) / (GATE_HI - GATE_LO), 0, 1))
            d, sd = np.array([shrunk(get, s, cap, t) for t in TEACHERS]).T
            # evidence: d above the other teachers' median, in bootstrap sd units;
            # a teacher the student did not move toward (d <= 0) is never raised
            z = np.clip((d - np.median(d)) / np.maximum(sd, 0.01), -4, 4)
            z = np.where(d > 0, z, np.minimum(z, 0))
            pres = 1 / (1 + np.exp(-(np.log(PRIOR / (1 - PRIOR)) + K * z)))
            p = FLOOR + gate * (pres - FLOOR)
            preds[sid][cap] = {t: round(float(x), 4) for t, x in zip(TEACHERS, p)}
            top = sorted(zip(TEACHERS, p, d), key=lambda x: -x[1])[:3]
            report.append(
                f"{s} {cap:9s} AUC(s,base)={sb:.2f} gate={gate:.2f} top: "
                + ", ".join(f"{t} {x:.2f} (d={dd:+.3f})" for t, x, dd in top)
            )
    for sid in NO_TEXT:
        preds[sid] = {cap: {t: PRIOR for t in TEACHERS} for cap in CAPS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"method": "discriminator", "students": preds}, indent=1) + "\n"
    )
    (out / "top_teachers.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
