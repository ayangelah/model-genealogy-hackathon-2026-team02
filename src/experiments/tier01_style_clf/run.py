"""Method A: output-style teacher classifier (Sun et al. 2025, Idiosyncrasies in LLMs).

Per capability, a classifier learns which of the 8 teachers wrote an answer. Grouped
(by prompt) cross-validation gives held-out accuracy and a confusion matrix; the same
folds score the student and base answers to the held-out prompts, so no text is ever
scored by a model that saw its prompt. Writes the evidence (confusion, accuracy, mean
teacher-probabilities, paired student-minus-base shifts) that predict.py maps to
presence probabilities.

Run on the team02 host with the method venv:
  $W/venv/bin/python run.py [--field reasoning] [--emb npz]  (W = work/style_clf)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import (  # noqa: E402
    CAPS,
    LABELS,
    TEACHERS,
    model_texts,
    prompts,
    teacher_texts,
)
from text import GPTOSS, MAXCH, answer, channel  # noqa: E402

WORK = Path("/home/team02/ethan-weight-fingerprint/outputs/tier01/work/style_clf")


def clean_reasoning(r) -> str:
    return "" if r in (None, "None") else str(r).strip()


def tfidf_fit(texts):
    w = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False
    )
    c = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
        lowercase=False,
    )
    w.fit(texts)
    c.fit(texts)
    return lambda xs: hstack([w.transform(xs), c.transform(xs)]).tocsr()


def run_cv(train, score, feats, n_splits=5):
    """train: list of (pid, teacher_idx, text); score: label -> pid -> text.

    Returns confusion counts, accuracy, label -> pid -> out-of-fold prob vector."""
    pids = sorted({p for p, _, _ in train})
    gkf = GroupKFold(n_splits=n_splits)
    conf = np.zeros((len(TEACHERS), len(TEACHERS)), int)
    oof = {lab: {} for lab in score}
    groups = [p for p, _, _ in train]
    for tr, te in gkf.split(train, groups=groups):
        held = {train[i][0] for i in te}
        f = feats([train[i][2] for i in tr])
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
        clf.fit(f([train[i][2] for i in tr]), [train[i][1] for i in tr])
        full = np.zeros((len(te), len(TEACHERS)))
        full[:, clf.classes_] = clf.predict_proba(f([train[i][2] for i in te]))
        for row, i in zip(full, te):
            conf[train[i][1], row.argmax()] += 1
        for lab, d in score.items():
            ps = [p for p in d if p in held]
            if ps:
                pr = np.zeros((len(ps), len(TEACHERS)))
                pr[:, clf.classes_] = clf.predict_proba(f([d[p] for p in ps]))
                oof[lab].update(zip(ps, pr))
    acc = np.trace(conf) / conf.sum()
    assert len(pids) >= n_splits
    return conf, acc, oof


def embed_feats(cache):
    """Features from precomputed embeddings (text -> vector); vectoriser is fixed."""
    return lambda _train: lambda xs: np.stack([cache[x] for x in xs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--emb", help="npz of text embeddings (texts, vecs) to use instead of TF-IDF"
    )
    ap.add_argument("--field", default="answer", choices=["answer", "reasoning"])
    ap.add_argument("--out", default="tfidf")
    a = ap.parse_args()

    P = prompts()
    T = teacher_texts()
    M = model_texts()
    cap_of = {p: P[p]["capability"] for p in P}
    print(
        "teacher x cap:",
        {t: {c: sum(cap_of[p] == c for p in T[t]) for c in CAPS} for t in TEACHERS},
    )
    print(
        "label x cap:",
        {lab: {c: sum(cap_of[p] == c for p in M[lab]) for c in CAPS} for lab in LABELS},
    )

    if a.field == "answer":
        ttext = {
            t: {p: r["text"].strip()[:MAXCH] for p, r in T[t].items()} for t in TEACHERS
        }
        mtext = {
            lab: {p: answer(lab, r)[:MAXCH] for p, r in M[lab].items()}
            for lab in LABELS
        }
    else:  # teacher reasoning vs gpt-oss analysis channel
        ttext = {
            t: {p: clean_reasoning(r.get("reasoning"))[:MAXCH] for p, r in T[t].items()}
            for t in TEACHERS
        }
        mtext = {
            lab: {p: channel(r["raw"], "analysis")[:MAXCH] for p, r in M[lab].items()}
            for lab in GPTOSS
        }
    ttext = {t: {p: x for p, x in d.items() if x} for t, d in ttext.items()}
    mtext = {lab: {p: x for p, x in d.items() if x} for lab, d in mtext.items()}

    if a.emb:
        z = np.load(a.emb, allow_pickle=True)
        cache = dict(zip(z["texts"], z["vecs"]))
        feats = embed_feats(cache)
    else:
        feats = tfidf_fit

    res = {"confusion": {}, "acc": {}, "means": {}, "paired": {}}
    oof_all = {}
    for c in CAPS:
        train = [
            (p, ti, x)
            for ti, t in enumerate(TEACHERS)
            for p, x in ttext[t].items()
            if cap_of[p] == c
        ]
        if len({p for p, _, _ in train}) < 5:
            continue
        score = {
            lab: {p: x for p, x in d.items() if cap_of[p] == c}
            for lab, d in mtext.items()
        }
        conf, acc, oof = run_cv(train, score, feats)
        oof_all[c] = oof
        res["confusion"][c] = conf.tolist()
        res["acc"][c] = acc
        res["means"][c] = {
            lab: dict(zip(TEACHERS, np.mean(list(v.values()), 0).round(4).tolist()))
            for lab, v in oof.items()
            if v
        }
        print(f"{c}: n={len(train)} grouped-CV acc={acc:.3f}")

    # paired student-minus-base shift per capability
    for lab, (_, base) in LABELS.items():
        if base is None:
            continue
        res["paired"][lab] = {}
        for c, oof in oof_all.items():
            s, b = oof.get(lab, {}), oof.get(base, {})
            com = sorted(set(s) & set(b))
            if len(com) < 10:
                continue
            d = np.array([s[p] - b[p] for p in com])
            se = d.std(0, ddof=1) / math.sqrt(len(com)) + 1e-6
            res["paired"][lab][c] = {
                "n": len(com),
                "mean_diff": dict(zip(TEACHERS, d.mean(0).round(4).tolist())),
                "z": dict(zip(TEACHERS, (d.mean(0) / se).round(2).tolist())),
            }

    # distance-from-base gate: share of prompts answered byte-identically to base
    same = {}
    for lab, (_, base) in LABELS.items():
        if base is None:
            continue
        com = set(M[lab]) & set(M[base])
        same[lab] = sum(M[lab][p]["text"] == M[base][p]["text"] for p in com) / max(
            1, len(com)
        )
    res["identical_to_base"] = same

    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"{a.out}_{a.field}.json"
    res["teachers"] = list(TEACHERS)
    res["settings"] = {
        "maxch": MAXCH,
        "feats": a.emb or "tfidf word1-2+char_wb2-5, LR C=10 balanced",
        "cv": "GroupKFold(5) by pid, per capability",
    }
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
