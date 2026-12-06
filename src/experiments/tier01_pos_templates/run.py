"""Method B: part-of-speech templates (Wadhwa et al., arXiv 2502.06659).

Stages (run on team02 with the venv in WORK/venv):
  tag    UPOS-tag every teacher, student and base response -> WORK/tags.json
  cv     grouped-by-prompt CV on teacher text, PoS templates vs word n-grams
  apply  grouped-by-prompt CV on teacher text; each student/base response is
         scored by the fold model that did not see its prompt, relative to the
         base; write predictions + raw vectors + diagnostics

usage: python run.py tag|cv|apply
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
import corpus  # noqa: E402

WORK = Path("/home/team02/ethan-weight-fingerprint/outputs/tier01/work/pos_templates")
SPACY_MODEL = (
    "/home/team02/model-genealogy/vector_math/.venv-analysis/lib/python3.11/"
    "site-packages/en_core_web_sm/en_core_web_sm-3.8.0"
)
MAX_TOKENS = 300  # truncate every response so length limits don't separate classes
MIN_DOCS = 3  # a template must occur in at least this many responses (training fold)
MIN_CLASS = 20  # a teacher needs this many responses in a capability to be a class
PRIOR, FLOOR = 0.22, 0.02
GATE_SCALE = 0.2  # 1 - text similarity at which a student is fully off its base
P_MAX = 0.6  # cap: one style classifier never makes a teacher near-certain
FULL_SHIFT = 0.2  # reliability-weighted mean probability shift that reaches P_MAX
Z_MIN = 2.0  # shifts below this paired z are treated as noise


def visible(r):
    """The answer a user sees: gpt-oss "text" also holds the analysis channel, so
    keep only the final channel. Responses without one (tool calls, cut-off
    analysis) are dropped: students emit far more of them than the base, a
    format shift that would read as teacher evidence."""
    raw = r.get("raw", "")
    if "<|channel|>" not in raw:
        return r["text"]
    if "<|channel|>final<|message|>" not in raw:
        return ""
    seg = raw.split("<|channel|>final<|message|>")[-1]
    for end in ("<|return|>", "<|end|>", "<|call|>"):
        seg = seg.split(end)[0]
    return seg


def tag():
    import spacy

    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])
    items = [
        (f"teacher_{t}", pid, r["text"])
        for t, rs in corpus.teacher_texts().items()
        for pid, r in rs.items()
    ] + [
        (label, pid, visible(r))
        for label, rs in corpus.model_texts().items()
        for pid, r in rs.items()
        if visible(r).strip()
    ]
    out = {}
    docs = nlp.pipe((x[2][:4000] for x in items), n_process=32, batch_size=16)
    for (src, pid, _), doc in zip(items, docs):
        toks = list(doc)[:MAX_TOKENS]
        out.setdefault(src, {})[pid] = {
            "pos": " ".join(t.pos_ if t.pos_ != "SPACE" else "NL" for t in toks),
            "words": " ".join(t.lower_ if not t.is_space else "NL" for t in toks),
        }
    (WORK / "tags.json").write_text(json.dumps(out))
    print({k: len(v) for k, v in out.items()})


def make_model(kind):
    if kind == "pos":
        vec = CountVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            lowercase=False,
            ngram_range=(4, 8),
            min_df=MIN_DOCS,
            max_features=30000,
        )
    else:
        vec = CountVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            lowercase=False,
            ngram_range=(1, 3),
            min_df=MIN_DOCS,
            max_features=30000,
        )
    return make_pipeline(
        vec,
        TfidfTransformer(sublinear_tf=True),
        LogisticRegression(C=10.0, max_iter=3000),
    )


def teacher_data(tags, cap):
    """Classes and (teacher, pid) rows for one capability; rare teachers dropped."""
    prompts = corpus.prompts()
    per_t = {
        t: [p for p in tags.get(f"teacher_{t}", {}) if prompts[p]["capability"] == cap]
        for t in corpus.TEACHERS
    }
    classes = [t for t in corpus.TEACHERS if len(per_t[t]) >= MIN_CLASS]
    rows = [(t, p) for t in classes for p in per_t[t]]
    return classes, rows


def cv():
    tags = json.loads((WORK / "tags.json").read_text())
    report, confs = {}, {}
    for cap in corpus.CAPS:
        classes, rows = teacher_data(tags, cap)
        y = np.array([classes.index(t) for t, _ in rows])
        groups = [p for _, p in rows]
        report[cap] = {"classes": classes, "n": len(rows)}
        for kind in ("pos", "words"):
            X = [tags[f"teacher_{t}"][p][kind] for t, p in rows]
            pred = np.zeros_like(y)
            for tr, te in GroupKFold(5).split(X, y, groups):
                m = make_model(kind).fit([X[i] for i in tr], y[tr])
                pred[te] = m.predict([X[i] for i in te])
            acc = float((pred == y).mean())
            report[cap][f"acc_{kind}"] = round(acc, 3)
            cm = confusion_matrix(y, pred, labels=range(len(classes)))
            confs.setdefault(kind, {})[cap] = {
                "classes": classes,
                "counts": cm.tolist(),
            }
        print(cap, report[cap], flush=True)
    (WORK / "cv_report.json").write_text(json.dumps(report, indent=1))
    (WORK / "confusion.json").write_text(json.dumps(confs["pos"], indent=1))
    (WORK / "confusion_words.json").write_text(json.dumps(confs["words"], indent=1))


def similarity(a, b):
    from difflib import SequenceMatcher

    return SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def apply(kind="pos"):
    tags = json.loads((WORK / "tags.json").read_text())
    prompts = corpus.prompts()
    cvr = json.loads((WORK / "cv_report.json").read_text())
    # chance-corrected held-out accuracy on teacher text, per capability
    rel = {
        c: max(
            0.0,
            (v[f"acc_{kind}"] - 1 / len(v["classes"])) / (1 - 1 / len(v["classes"])),
        )
        for c, v in cvr.items()
    }
    raw, preds, diag = {}, {}, {}
    for cap in corpus.CAPS:
        classes, rows = teacher_data(tags, cap)
        X = [tags[f"teacher_{t}"][p][kind] for t, p in rows]
        y = np.array([classes.index(t) for t, _ in rows])
        cap_pids = [p for p in prompts if prompts[p]["capability"] == cap]
        # out-of-fold: a prompt is scored only by a model that never trained on
        # it; prompts no teacher answered are unseen by every fold, use fold 0
        folds = list(GroupKFold(5).split(X, y, [p for _, p in rows]))
        fold_of = {rows[i][1]: f for f, (_, te) in enumerate(folds) for i in te}
        probs = {}
        for f, (tr, _) in enumerate(folds):
            m = make_model(kind).fit([X[i] for i in tr], y[tr])
            for label in corpus.LABELS:
                got = tags.get(label, {})
                pids = [p for p in cap_pids if p in got and fold_of.get(p, 0) == f]
                if pids:
                    P = np.zeros((len(pids), len(classes)))
                    P[:, m.classes_] = m.predict_proba([got[p][kind] for p in pids])
                    probs.setdefault(label, {}).update(zip(pids, P))
        for label, pr in probs.items():
            P = np.array(list(pr.values()))
            raw.setdefault(label, {})[cap] = {
                "n": len(pr),
                "mean": dict(zip(classes, P.mean(0).round(4).tolist())),
            }
        for label, (sid, base) in corpus.LABELS.items():
            if base is None:
                continue
            common = [p for p in probs.get(label, {}) if p in probs.get(base, {})]
            cell = {t: PRIOR for t in corpus.TEACHERS}
            if len(common) < 10:
                preds.setdefault(sid, {})[cap] = cell
                continue
            D = np.array([probs[label][p] - probs[base][p] for p in common])
            d, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(len(common)) + 1e-9
            z = np.clip(d / se, -6, 6)
            # divergence of the student's own text from its base, per prompt
            sim = np.mean(
                [
                    similarity(tags[label][p]["words"], tags[base][p]["words"])
                    for p in common
                ]
            )
            gate = float(np.clip((1 - sim) / GATE_SCALE, 0, 1))
            # teachers too rare to be a class keep the prior, gated like the rest
            cell = {
                t: round(FLOOR + gate * (PRIOR - FLOOR), 4) for t in corpus.TEACHERS
            }
            # one-sided: shifts are zero-sum across teachers, so a fall says
            # little about absence; only significant rises lift a teacher
            for i, t in enumerate(classes):
                e = rel[cap] * d[i] / FULL_SHIFT if z[i] > Z_MIN else 0.0
                p = PRIOR + (P_MAX - PRIOR) * min(e, 1.0)
                cell[t] = round(float(FLOOR + gate * (p - FLOOR)), 4)
            preds.setdefault(sid, {})[cap] = cell
            diag.setdefault(label, {})[cap] = {
                "n": len(common),
                "sim_to_base": round(float(sim), 3),
                "gate": round(gate, 3),
                "shift": dict(zip(classes, d.round(4).tolist())),
                "z": dict(zip(classes, z.round(2).tolist())),
            }
    for sid in corpus.NO_TEXT:
        preds[sid] = {c: {t: PRIOR for t in corpus.TEACHERS} for c in corpus.CAPS}
    suffix = "" if kind == "pos" else "_words"
    (WORK / f"raw_vectors{suffix}.json").write_text(json.dumps(raw, indent=1))
    (WORK / f"diag{suffix}.json").write_text(json.dumps(diag, indent=1))
    (WORK / f"predictions{suffix}.json").write_text(
        json.dumps({"method": "pos_templates" + suffix, "students": preds}, indent=1)
    )
    for label, caps in diag.items():
        for cap, v in caps.items():
            top = sorted(v["z"].items(), key=lambda kv: -kv[1])[:3]
            print(label, cap, "sim", v["sim_to_base"], "gate", v["gate"], top)


if __name__ == "__main__":
    {"tag": tag, "cv": cv, "apply": apply, "apply_words": lambda: apply("words")}[
        sys.argv[1]
    ]()
