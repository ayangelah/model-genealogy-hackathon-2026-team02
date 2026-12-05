"""Method F, step 1: out-of-fold teacher-probability vectors for mixture correction.

Re-runs the classifiers of method A (TF-IDF answer; reasoning trace for gpt-oss) and
method B (PoS templates; word n-grams) with grouped CV by prompt, and keeps what the
stored A/B outputs lack: the soft confusion (mean out-of-fold probability vector per
true teacher), the hard confusion, and per-prompt out-of-fold probability vectors for
every student and base. Students are always scored by a fold model that did not see
the prompt (B's own apply step fits on all prompts). A's and B's code is imported
read-only.

Run on the team02 host with method A's venv (sklearn):
  PYTHONDONTWRITEBYTECODE=1 $A/venv/bin/python extract.py   (A = work/style_clf)
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tier01"))
sys.path.insert(0, str(EXP / "tier01_style_clf"))
from corpus import (  # noqa: E402
    CAPS,
    LABELS,
    TEACHERS,
    model_texts,
    prompts,
    teacher_texts,
)
from text import GPTOSS, MAXCH, answer, channel  # noqa: E402

WORK = Path("/home/team02/ethan-weight-fingerprint/outputs/tier01/work")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = load("a_run", EXP / "tier01_style_clf" / "run.py")
B = load("b_run", EXP / "tier01_pos_templates" / "run.py")


def grouped_oof(rows, score, fit_predict):
    """rows: (pid, class_idx, x); score: label -> pid -> x.

    Returns out-of-fold teacher probs (n_rows x k) and label -> pid -> prob list."""
    groups = [p for p, _, _ in rows]
    y = np.array([c for _, c, _ in rows])
    oof = np.zeros((len(rows), y.max() + 1))
    mo = {lab: {} for lab in score}
    for tr, te in GroupKFold(5).split(rows, groups=groups):
        held = {rows[i][0] for i in te}
        tests = [rows[i][2] for i in te]
        extra = {lab: [p for p in d if p in held] for lab, d in score.items()}
        flat = [score[lab][p] for lab, ps in extra.items() for p in ps]
        P = fit_predict([rows[i][2] for i in tr], y[tr], tests + flat)
        oof[te] = P[: len(te)]
        k = len(te)
        for lab, ps in extra.items():
            for p in ps:
                mo[lab][p] = P[k].round(5).tolist()
                k += 1
    return y, oof, mo


def summarise(classes, y, oof, mo):
    k = len(classes)
    hard = np.zeros((k, k), int)
    soft = np.zeros((k, k))
    for yi, row in zip(y, oof):
        hard[yi, row.argmax()] += 1
        soft[yi] += row
    soft /= np.bincount(y, minlength=k)[:, None]
    return {
        "classes": classes,
        "hard": hard.tolist(),
        "soft": soft.round(5).tolist(),
        "acc": float(np.trace(hard) / hard.sum()),
        "probs": mo,
    }


def a_fit_predict(xtr, ytr, xte):
    f = A.tfidf_fit(xtr)
    clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
    clf.fit(f(xtr), ytr)
    out = np.zeros((len(xte), ytr.max() + 1))
    out[:, clf.classes_] = clf.predict_proba(f(xte))
    return out


def b_fit_predict(kind):
    def go(xtr, ytr, xte):
        m = B.make_model(kind).fit(xtr, ytr)
        out = np.zeros((len(xte), ytr.max() + 1))
        out[:, m.classes_] = m.predict_proba(xte)
        return out

    return go


def source_a(field):
    P, T, M = prompts(), teacher_texts(), model_texts()
    cap_of = {p: P[p]["capability"] for p in P}
    if field == "answer":
        tt = {
            t: {p: r["text"].strip()[:MAXCH] for p, r in T[t].items()} for t in TEACHERS
        }
        mt = {
            lab: {p: answer(lab, r)[:MAXCH] for p, r in M[lab].items()}
            for lab in LABELS
        }
    else:
        tt = {
            t: {
                p: A.clean_reasoning(r.get("reasoning"))[:MAXCH]
                for p, r in T[t].items()
            }
            for t in TEACHERS
        }
        mt = {
            lab: {p: channel(r["raw"], "analysis")[:MAXCH] for p, r in M[lab].items()}
            for lab in GPTOSS
        }
    out = {}
    for c in CAPS:
        classes = [
            t
            for t in TEACHERS
            if sum(bool(x) and cap_of[p] == c for p, x in tt[t].items()) >= 10
        ]
        rows = [
            (p, ci, x)
            for ci, t in enumerate(classes)
            for p, x in tt[t].items()
            if x and cap_of[p] == c
        ]
        score = {
            lab: {p: x for p, x in d.items() if x and cap_of[p] == c}
            for lab, d in mt.items()
        }
        out[c] = summarise(classes, *grouped_oof(rows, score, a_fit_predict))
        print("A", field, c, classes, round(out[c]["acc"], 3), flush=True)
    return out


def source_b(kind):
    tags = json.loads((B.WORK / "tags.json").read_text())
    P = prompts()
    out = {}
    for c in CAPS:
        classes, trows = B.teacher_data(tags, c)
        rows = [(p, classes.index(t), tags[f"teacher_{t}"][p][kind]) for t, p in trows]
        score = {
            lab: {
                p: v[kind]
                for p, v in tags.get(lab, {}).items()
                if P[p]["capability"] == c and v[kind]
            }
            for lab in LABELS
        }
        out[c] = summarise(classes, *grouped_oof(rows, score, b_fit_predict(kind)))
        print("B", kind, c, classes, round(out[c]["acc"], 3), flush=True)
    return out


def main():
    res = {
        "A_answer": source_a("answer"),
        "A_reasoning": source_a("reasoning"),
        "B_pos": source_b("pos"),
        "B_words": source_b("words"),
    }
    d = WORK / "mixture"
    d.mkdir(parents=True, exist_ok=True)
    (d / "vectors.json").write_text(json.dumps(res))
    print("wrote", d / "vectors.json")


if __name__ == "__main__":
    main()
