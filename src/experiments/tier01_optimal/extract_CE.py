"""Standardised per-cell evidence z for methods C (dataset inference) and E
(discriminator): z = (s_student - s_base) / SE, positive = moved toward the teacher.

C: s = mean per-token answer log-prob of the teacher's text under the model (from
   the saved per-token scores of tier01_dataset_inference/score.py). The written z
   is centred: the median over the 8 teachers of (s_student - s_base) is subtracted
   first, because fine-tuning raises log-prob on every teacher's text. SE is a
   prompt bootstrap (student and base paired on the same text, all teachers
   resampled jointly so the median is inside the bootstrap). Raw z is kept under
   "students_raw".
E: s = -AUC(model vs teacher), so s_student - s_base = d = AUC(base,T) - AUC(S,T),
   with the shipped run-3 combination: capability d averaged with the pilot-pool d
   (null where the capability cell had too few prompts; the shipped pilot-only
   fallback says nothing about that capability), SE = the matching
   average of the saved 300-sample paired prompt-bootstrap sds (seed 0, run.py).

usage (server): uv run --locked python extract_CE.py <out dir>
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/experiments/tier01"))
from corpus import CAPS, LABELS, TEACHERS, prompts  # noqa: E402

WORK = ROOT / "outputs/tier01/work"
STUDENTS = (
    "378bfb1c",
    "d0f25bd6",
    "fc7a68f0",
    "d3b3835d",
    "397bf05a",
    "5ea7dcfd",
    "1332faaf",
    "f1321ca9",
)
BOOT = 1000


def z_of(num: float, se: float) -> float | None:
    if np.isnan(num):
        return None
    if se == 0:  # student reproduces its base exactly: no movement at all
        return 0.0 if num == 0 else None
    return round(float(num / se), 3)


def load_scores(label: str) -> dict[tuple[str, str], float]:
    out = {}
    with open(WORK / "dataset_inference/scores" / f"{label}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[(r["teacher"], r["pid"])] = float(np.mean(r["logp"]))
    return out


def method_c() -> tuple[dict, dict]:
    P = prompts()
    cache = {}
    cent, raw = {}, {}
    rng = np.random.default_rng(0)
    for s in STUDENTS:
        sid, base = LABELS[s]
        for lab in (s, base):
            if lab not in cache:
                cache[lab] = load_scores(lab)
        S, B = cache[s], cache[base]
        cent[sid], raw[sid] = {}, {}
        for cap in CAPS:
            pids = sorted(p for p, r in P.items() if r["capability"] == cap)
            D = np.array(
                [
                    [S[(t, p)] - B[(t, p)] if (t, p) in S else np.nan for t in TEACHERS]
                    for p in pids
                ]
            )
            delta = np.nanmean(D, axis=0)
            idx = rng.integers(0, len(pids), size=(BOOT, len(pids)))
            boot = np.stack([np.nanmean(D[i], axis=0) for i in idx])
            se_raw = boot.std(axis=0, ddof=1)
            se_c = (boot - np.median(boot, axis=1, keepdims=True)).std(axis=0, ddof=1)
            c = delta - np.median(delta)
            raw[sid][cap] = {
                t: z_of(delta[k], se_raw[k]) for k, t in enumerate(TEACHERS)
            }
            cent[sid][cap] = {t: z_of(c[k], se_c[k]) for k, t in enumerate(TEACHERS)}
    return cent, raw


def method_e() -> dict:
    rows = json.loads((WORK / "discriminator/run3/cells.json").read_text())["rows"]
    get = {(r["student"], r["scope"], r["teacher"]): r for r in rows}
    out = {}
    for s in STUDENTS:
        sid = LABELS[s][0]
        out[sid] = {}
        for cap in CAPS:
            out[sid][cap] = {}
            for t in TEACHERS:
                c, p = get[(s, cap, t)], get[(s, "pilot", t)]
                # no capability-specific cell: the shipped pilot-pool fallback
                # carries no evidence about this capability, so leave it null
                if c["d"] is None or np.isnan(c["d"]):
                    out[sid][cap][t] = None
                    continue
                d, sd = 0.5 * (c["d"] + p["d"]), 0.5 * (c["d_sd"] + p["d_sd"])
                out[sid][cap][t] = z_of(d, sd)
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cent, raw = method_c()
    (out / "C.json").write_text(
        json.dumps(
            {
                "method": "C",
                "definition": "z = [(s_S - s_B) - median_teachers(s_S - s_B)] / SE, s "
                "= mean "
                "per-token log-prob of the teacher's answer under the model (base chat "
                "template, <=1024 answer tokens); SE from a 1000-sample prompt "
                "bootstrap "
                "(seed 0), student/base paired, teachers resampled jointly. "
                "students_raw: "
                "same without the median centring.",
                "students": cent,
                "students_raw": raw,
            },
            indent=1,
        )
        + "\n"
    )
    (out / "E.json").write_text(
        json.dumps(
            {
                "method": "E",
                "definition": "z = d / SE, d = AUC(base vs T) - AUC(student vs T) "
                "(held-out "
                "logistic-regression discriminator, run 3), capability d averaged "
                "with the "
                "pilot-pool d as shipped; null where the capability cell had < 20 "
                "prompts; "
                "SE = matching average of the saved 300-sample paired "
                "prompt-bootstrap sds "
                "(seed 0). Not centred.",
                "students": method_e(),
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
