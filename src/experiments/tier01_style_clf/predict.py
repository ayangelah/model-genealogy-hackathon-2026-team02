"""Map run.py evidence to calibrated presence probabilities (predictions JSON).

usage: predict.py ANSWER_JSON [--reasoning REASONING_JSON] --out PRED_JSON
For gpt-oss students the reasoning-channel evidence (teacher reasoning vs the student's
analysis channel) replaces the answer evidence for teachers that return reasoning.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import CAPS, LABELS, NO_TEXT, TEACHERS  # noqa: E402
from text import GPTOSS  # noqa: E402

PRIOR = 0.22  # best constant on the public dry runs
P0 = 0.28  # prior for changed students: two of nine public students look teacher-free
FLOOR = 0.02  # student identical to its base
K0 = 0.6  # logit shift per clipped z at perfect CV accuracy
LO, HI = 0.05, 0.85


def logit(p):
    return math.log(p / (1 - p))


def sig(x):
    return 1 / (1 + math.exp(-x))


def clip(p):
    return min(HI, max(LO, p))


def shifts(lab, ans, rea):
    """capability -> teacher -> logit shift, from clipped paired z scaled by CV acc."""
    out = {}
    for c, pr in ans["paired"].get(lab, {}).items():
        out[c] = {}
        for ti, t in enumerate(TEACHERS):
            src = pr
            acc = ans["acc"][c]
            rp = rea["paired"].get(lab, {}).get(c) if rea and lab in GPTOSS else None
            if rp and sum(rea["confusion"][c][ti]) > 0:
                src, acc = rp, rea["acc"][c]
            k = K0 * max(0.0, (acc - 1 / 8) / (1 - 1 / 8))
            z = min(4.0, max(-3.0, src["z"][t]))
            # softmax shifts sum to zero, so a drop is weaker evidence than a rise
            out[c][t] = k * (z if z > 0 else 0.5 * z)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer")
    ap.add_argument("--reasoning")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ans = json.loads(Path(a.answer).read_text())
    rea = json.loads(Path(a.reasoning).read_text()) if a.reasoning else None

    preds = {}
    for lab, (sid, base) in LABELS.items():
        if base is None:
            continue
        if ans["identical_to_base"][lab] >= 0.95:
            preds[sid] = {c: {t: FLOOR for t in TEACHERS} for c in CAPS}
            continue
        sh = shifts(lab, ans, rea)
        cells = {}
        for c in CAPS:
            if c in sh:
                cells[c] = {t: clip(sig(logit(P0) + sh[c][t])) for t in TEACHERS}
            else:  # no paired evidence: half the mean shift over other capabilities
                cells[c] = {
                    t: clip(
                        sig(logit(P0) + 0.5 * sum(s[t] for s in sh.values()) / len(sh))
                    )
                    for t in TEACHERS
                }
        preds[sid] = cells
    for sid in NO_TEXT:
        preds[sid] = {c: {t: PRIOR for t in TEACHERS} for c in CAPS}
    Path(a.out).write_text(
        json.dumps({"method": "style_clf", "students": preds}, indent=1)
    )


if __name__ == "__main__":
    main()
