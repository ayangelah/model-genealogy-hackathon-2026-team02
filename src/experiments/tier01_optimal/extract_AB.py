"""Standardized per-cell evidence z for methods A (style_clf) and B (pos_templates).

z = (s_student - s_base) / SE, where s_model is the mean predicted probability of a
teacher over the capability's prompts that both student and base answered, and SE is
the bootstrap standard error of that difference (prompts resampled jointly, seed 0).
Reuses each method's own feature/classifier code and settings; nothing is retuned.

  A: TF-IDF answer classifier, out-of-fold over GroupKFold(5) by prompt (run.py
     run_cv). For gpt-oss students, teachers with reasoning traces use the
     reasoning-trace classifier on the analysis channel, as predict.py shipped.
  B: PoS 4-8-gram classifier fit on all teacher text (run.py apply, kind="pos").

base_gptoss agentic generations are missing from the assembled corpus (an empty
queue copy overwrote them), so they are read from the queue output that has them.

Run on the team02 host with the pos_templates venv (sklearn, scipy, spaCy):
  outputs/tier01/work/pos_templates/venv/bin/python extract_AB.py OUT_DIR
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tier01"))
sys.path.insert(0, str(EXP / "tier01_style_clf"))
import corpus  # noqa: E402
from text import GPTOSS, MAXCH, answer, channel  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = load("style_run", EXP / "tier01_style_clf" / "run.py")
B = load("pos_run", EXP / "tier01_pos_templates" / "run.py")

BASE_GPTOSS_AGENTIC = Path(
    "/home/team02/model-genealogy/outputs/4d484a6e7e244eb59b5d72d05833665d/base_gptoss.jsonl"
)
SPACY_MODEL = (
    "/home/team02/.cache/uv/archive-v0/LWFUPlAUiO9FvbsYBN1qj/en_core_web_sm/"
    "en_core_web_sm-3.8.0"
)
STUDENTS = [
    "378bfb1c",
    "d0f25bd6",
    "fc7a68f0",
    "d3b3835d",
    "397bf05a",
    "5ea7dcfd",
    "1332faaf",
    "f1321ca9",
]
N_BOOT, MIN_N = 1000, 10


def model_texts():
    M = corpus.model_texts()
    if not any(p.startswith("a") for p in M["base_gptoss"]):
        for line in BASE_GPTOSS_AGENTIC.read_text().splitlines():
            r = json.loads(line)
            M["base_gptoss"][r["pid"]] = r
    return M


def zscore(s, b):
    """s, b: pid -> prob vector over TEACHERS (nan where the teacher has no class)."""
    com = sorted(set(s) & set(b))
    if len(com) < MIN_N:
        return None
    d = np.array([s[p] - b[p] for p in com])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(com), size=(N_BOOT, len(com)))
    se = d[idx].mean(1).std(0, ddof=1)
    # se == 0 only for a student identical to its base (d == 0): no shift, z = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        z = d.mean(0) / se
    z[se == 0] = 0.0
    return z


def method_a(M):
    P, T = corpus.prompts(), corpus.teacher_texts()
    cap_of = {p: P[p]["capability"] for p in P}
    oof = {}
    for field in ("answer", "reasoning"):
        if field == "answer":
            tt = {t: {p: r["text"].strip()[:MAXCH] for p, r in T[t].items()} for t in T}
            mt = {
                lab: {p: answer(lab, r)[:MAXCH] for p, r in M[lab].items()}
                for lab in corpus.LABELS
            }
        else:
            tt = {
                t: {
                    p: A.clean_reasoning(r.get("reasoning"))[:MAXCH]
                    for p, r in T[t].items()
                }
                for t in T
            }
            mt = {
                lab: {
                    p: channel(r["raw"], "analysis")[:MAXCH] for p, r in M[lab].items()
                }
                for lab in GPTOSS
            }
        tt = {t: {p: x for p, x in d.items() if x} for t, d in tt.items()}
        mt = {lab: {p: x for p, x in d.items() if x} for lab, d in mt.items()}
        for c in corpus.CAPS:
            train = [
                (p, ti, x)
                for ti, t in enumerate(corpus.TEACHERS)
                for p, x in tt[t].items()
                if cap_of[p] == c
            ]
            score = {
                lab: {p: x for p, x in d.items() if cap_of[p] == c}
                for lab, d in mt.items()
            }
            conf, acc, o = A.run_cv(train, score, A.tfidf_fit)
            oof[field, c] = (conf, o)
            print("A", field, c, f"acc={acc:.3f}", flush=True)
    out = {}
    for lab in STUDENTS:
        base = corpus.LABELS[lab][1]
        out[lab] = {}
        for c in corpus.CAPS:
            conf, o = oof["answer", c]
            za = zscore(o.get(lab, {}), o.get(base, {}))
            zr = None
            if lab in GPTOSS:
                rconf, ro = oof["reasoning", c]
                zr = zscore(ro.get(lab, {}), ro.get(base, {}))
            cell = {}
            for ti, t in enumerate(corpus.TEACHERS):
                # predict.py: reasoning evidence wins where the teacher has traces
                z = zr if zr is not None and rconf[ti].sum() > 0 else za
                cell[t] = None if z is None else round(float(z[ti]), 3)
            out[lab][c] = cell
    return out


def method_b(M):
    tags = json.loads((B.WORK / "tags.json").read_text())
    missing = [
        (lab, p, B.visible(r))
        for lab, rs in M.items()
        for p, r in rs.items()
        if p not in tags.get(lab, {}) and B.visible(r).strip()
    ]
    if missing:
        import spacy

        nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])
        for (lab, p, _), doc in zip(missing, nlp.pipe(x[2][:4000] for x in missing)):
            toks = list(doc)[: B.MAX_TOKENS]
            tags.setdefault(lab, {})[p] = {
                "pos": " ".join(t.pos_ if t.pos_ != "SPACE" else "NL" for t in toks),
                "words": " ".join(t.lower_ if not t.is_space else "NL" for t in toks),
            }
        print("B tagged", len(missing), "new responses", flush=True)
    P = corpus.prompts()
    out = {lab: {} for lab in STUDENTS}
    for c in corpus.CAPS:
        classes, rows = B.teacher_data(tags, c)
        model = B.make_model("pos").fit(
            [tags[f"teacher_{t}"][p]["pos"] for t, p in rows],
            [classes.index(t) for t, _ in rows],
        )
        cols = [classes.index(t) if t in classes else None for t in corpus.TEACHERS]
        probs = {}
        for lab in corpus.LABELS:
            got = tags.get(lab, {})
            pids = [p for p in got if P[p]["capability"] == c]
            if pids:
                pr = model.predict_proba([got[p]["pos"] for p in pids])
                full = np.array(
                    [[r[i] if i is not None else np.nan for i in cols] for r in pr]
                )
                probs[lab] = dict(zip(pids, full))
        for lab in STUDENTS:
            z = zscore(probs.get(lab, {}), probs.get(corpus.LABELS[lab][1], {}))
            out[lab][c] = {
                t: None if z is None or np.isnan(z[i]) else round(float(z[i]), 3)
                for i, t in enumerate(corpus.TEACHERS)
            }
        print("B", c, "classes", classes, flush=True)
    return out


DEF = (
    "z = (s_student - s_base) / SE per (student, capability, teacher). s_model = mean "
    "predicted probability of the teacher over the capability's prompts answered by "
    "both student and base; SE = bootstrap SE of the difference (prompts resampled "
    f"jointly, {N_BOOT} resamples, seed 0). "
    f"Null when fewer than {MIN_N} paired prompts. "
)
CLF = {
    "A": "Classifier: method A TF-IDF answer LR, out-of-fold GroupKFold(5); gpt-oss "
    "students use the reasoning-trace classifier on the analysis channel for teachers "
    "with traces (all but maverick, large3).",
    "B": "Classifier: method B PoS 4-8-gram LR fit on all teacher text; gpt-oss final "
    "channel only.",
}


def main():
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    M = model_texts()
    for name, fn in (("A", method_a), ("B", method_b)):
        res = fn(M)
        doc = {
            "method": name,
            "definition": DEF + CLF[name],
            "students": {corpus.LABELS[lab][0]: res[lab] for lab in STUDENTS},
        }
        (outdir / f"{name}.json").write_text(json.dumps(doc, indent=1))
        print("wrote", outdir / f"{name}.json", flush=True)


if __name__ == "__main__":
    main()
