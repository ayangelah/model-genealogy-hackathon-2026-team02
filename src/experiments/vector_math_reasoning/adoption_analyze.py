"""Answer-adoption test, steps 4 and 5: do students adopt their teacher's answers? CPU only.

Score for student S (base B), capability c and teacher K:
  over the questions of c where K gave a parsed letter that differs from the plurality
  letter of the teachers, the mean of  log p_S(K's letter) - log p_B(K's letter).
Fixed before any local score was seen:
  - p(letter) = p("X") + p(" X") at the answer position, renormalised over the ten letters.
    The un-renormalised version is reported as a sensitivity check.
  - plurality = the single most frequent parsed letter among the eight teachers (K included);
    questions with a tie for most frequent, or fewer than three parsed answers, are not used.
  - a teacher with fewer than MIN_N such questions is not ranked for that capability.
  - bootstrap: 1000 resamples of the capability's questions, seed 0, percentile intervals.

usage: adoption_analyze.py [--teachers-only] [--scores DIR] [--out FILE]
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

A = Path("/home/team02/model-genealogy/vector_math/results/reasoning/adoption")
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default=str(A / "scores"))
ap.add_argument("--out", default=str(A / "analysis.json"))
ap.add_argument("--tables", default=str(A / "tables.md"))
ap.add_argument("--teachers-only", action="store_true")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
LETTERS = "ABCDEFGHIJ"
CAPS = ["math", "reasoning"]
MIN_N, SEED = 10, 0
STUDENTS = [  # in the order of the pass criteria
    dict(id="d3b3835d", base="base_gemma31", math="large", reasoning="large"),
    dict(id="fc7a68f0", base="base_gemma31", math="large", reasoning="large"),
    dict(id="d0f25bd6", base="base_gemma12", math="large", reasoning="muse"),
    dict(id="378bfb1c", base="base_gemma12", math="beam", reasoning="beam"),
    dict(id="397bf05a", base="base_gptoss", math="beam", reasoning=None),
    dict(id="5ea7dcfd", base="base_gptoss", math="beam", reasoning=None),
]
L = []
w = L.append

# ---------- teachers ----------
qs = [json.loads(x) for x in (A / "questions.jsonl").read_text().splitlines()]
qcap = {q["qid"]: q["capability"] for q in qs}
key = {q["qid"]: q["answer"] for q in qs}
ans, tstat = {}, {}
for t in TEACHERS:
    rows = {}
    for line in (A / "teachers" / f"teacher_{t}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["qid"] in rows and rows[r["qid"]]["http"] == 200 and not rows[r["qid"]]["error"]:
            continue  # keep the first successful call
        rows[r["qid"]] = r
    ans[t] = {q: r["letter"] for q, r in rows.items() if r["http"] == 200 and not r["error"] and r["letter"]}
    tstat[t] = {c: Counter() for c in CAPS}
    for q in qs:
        r = rows.get(q["qid"])
        s = "not asked" if r is None else "error" if r["http"] != 200 or r["error"] else r["parse"]
        tstat[t][q["capability"]][s if s in ("not asked", "error", "empty", "unparsed") else "parsed"] += 1
        tstat[t][q["capability"]]["hit_limit"] += bool(r and r.get("finish_reason") == "length")
        tstat[t][q["capability"]]["correct"] += ans[t].get(q["qid"]) == q["answer"]

plur, qstat = {}, {c: Counter() for c in CAPS}
for q in qs:
    got = [ans[t][q["qid"]] for t in TEACHERS if q["qid"] in ans[t]]
    st = qstat[q["capability"]]
    st["questions"] += 1
    st["all eight parsed"] += len(got) == 8
    st["non-unanimous (among parsed answers)"] += len(set(got)) > 1
    st["non-unanimous, all eight parsed"] += len(got) == 8 and len(set(got)) > 1
    cnt = Counter(got).most_common()
    if len(got) < 3:
        st["unusable: fewer than three parsed answers"] += 1
    elif len(cnt) > 1 and cnt[0][1] == cnt[1][1]:
        st["unusable: tie for plurality"] += 1
    else:
        plur[q["qid"]] = cnt[0][0]
        st["plurality defined"] += 1
        st["plurality equals the key"] += cnt[0][0] == q["answer"]
dev = {c: {t: [q["qid"] for q in qs if q["capability"] == c and q["qid"] in plur and q["qid"] in ans[t]
               and ans[t][q["qid"]] != plur[q["qid"]]] for t in TEACHERS} for c in CAPS}

w("## Teacher answers\n")
w("| teacher | capability | parsed | empty | unparsed | error | not asked | hit 2000-token limit | correct of 300 | answers differing from plurality | of those, correct |\n" + "|---" * 11 + "|")
for t in TEACHERS:
    for c in CAPS:
        s = tstat[t][c]
        w(f"| {t} | {c} | {s['parsed']} | {s['empty']} | {s['unparsed']} | {s['error']} | {s['not asked']} | {s['hit_limit']} | {s['correct']} "
          f"| {len(dev[c][t])} | {sum(ans[t][q] == key[q] for q in dev[c][t])} |")
w("\n## Agreement between teachers\n")
names = list(qstat["math"])
w("| | math | reasoning |\n|---|---|---|")
for n in names:
    w(f"| {n} | {qstat['math'][n]} | {qstat['reasoning'][n]} |")
summary = dict(teacher_stats={t: {c: dict(tstat[t][c]) for c in CAPS} for t in TEACHERS}, question_stats={c: dict(qstat[c]) for c in CAPS},
               n_deviating={c: {t: len(dev[c][t]) for t in TEACHERS} for c in CAPS})
if a.teachers_only:
    print("\n".join(L))
    raise SystemExit(0)


# ---------- local scores ----------
def load(label):
    d = json.loads((Path(a.scores) / f"{label}.json").read_text())
    norm, raw, mass = {}, {}, []
    for qid, r in d["scores"].items():
        p = np.exp(np.array(r["lp_plain"])) + np.array([math.exp(x) if x is not None else 0.0 for x in r["lp_spaced"]])
        mass.append(p.sum())
        raw[qid] = np.log(np.maximum(p, 1e-30))
        norm[qid] = raw[qid] - np.log(max(p.sum(), 1e-30))
    acc = {c: float(np.mean([LETTERS[int(np.argmax(norm[q]))] == key[q] for q in norm if qcap[q] == c])) for c in CAPS}
    return dict(norm=norm, raw=raw, mass=float(np.mean(mass)), mass_min=float(np.min(mass)), acc=acc, meta=d["meta"])


labels = sorted({s["id"] for s in STUDENTS} | {s["base"] for s in STUDENTS} | {"base_apertus"})
M = {l: load(l) for l in labels if (Path(a.scores) / f"{l}.json").exists()}
w("\n## Local models at the answer position\n")
w("| model | prompt handling | mean probability on the ten letters | lowest | top letter correct, math | top letter correct, reasoning |\n|---|---|---|---|---|---|")
for l, m in M.items():
    w(f"| {l} | {m['meta']['prompt_handling']} | {m['mass']:.3f} | {m['mass_min']:.3f} | {m['acc']['math']:.0%} | {m['acc']['reasoning']:.0%} |")


def gains(s, c, kind):
    """-> {teacher: array of per-question gains aligned with dev[c][teacher]}"""
    S, B = M[s["id"]][kind], M[s["base"]][kind]
    return {t: np.array([S[q][LETTERS.index(ans[t][q])] - B[q][LETTERS.index(ans[t][q])] for q in dev[c][t]]) for t in TEACHERS}


def ranks(score):
    order = sorted((t for t in score if score[t] == score[t]), key=lambda t: -score[t])
    return {t: order.index(t) + 1 for t in order}


rng = np.random.default_rng(SEED)
res = {}
for s in STUDENTS:
    if s["id"] not in M or s["base"] not in M:
        continue
    for c in CAPS:
        cq = [q["qid"] for q in qs if q["capability"] == c]
        pos = {q: i for i, q in enumerate(cq)}
        out = {}
        for kind in ("norm", "raw"):
            g = gains(s, c, kind)
            ok = [t for t in TEACHERS if len(dev[c][t]) >= MIN_N]
            point = {t: float(g[t].mean()) for t in ok}
            idx = {t: np.array([pos[q] for q in dev[c][t]]) for t in ok}
            bs = {t: [] for t in ok}
            r1 = Counter()
            for _ in range(a.boot):
                wgt = np.bincount(rng.integers(0, len(cq), len(cq)), minlength=len(cq))
                sc = {}
                for t in ok:
                    ww = wgt[idx[t]]
                    sc[t] = float((g[t] * ww).sum() / ww.sum()) if ww.sum() else float("nan")
                    bs[t].append(sc[t])
                rk = ranks(sc)
                r1[min(rk, key=rk.get)] += 1
            out[kind] = dict(score=point, n={t: len(dev[c][t]) for t in TEACHERS}, rank=ranks(point),
                             ci={t: [float(np.nanpercentile(bs[t], 2.5)), float(np.nanpercentile(bs[t], 97.5))] for t in ok},
                             p_rank1={t: r1[t] / a.boot for t in ok}, boot_top=[max(b) for b in zip(*bs.values())])
        res[(s["id"], c)] = out


def table(kind, title):
    w(f"\n## {title}\n")
    w("| student | base | capability | true teacher | rank of true teacher | first? | true teacher score [95% CI] | n | bootstrap P(rank 1) | "
      + " | ".join(TEACHERS) + " |\n" + "|---" * (9 + len(TEACHERS)) + "|")
    for s in STUDENTS:
        for c in CAPS:
            r = res.get((s["id"], c), {}).get(kind)
            if not r:
                w(f"| {s['id']} | {s['base']} | {c} | {s[c] or 'none'} | scores missing |" + " |" * (5 + len(TEACHERS)))
                continue
            t = s[c]
            cells = " | ".join(f"{r['score'][k]:+.3f} ({r['n'][k]})" if k in r["score"] else f"not ranked ({r['n'][k]})" for k in TEACHERS)
            if t and t in r["score"]:
                head = f"{r['rank'][t]} of {len(r['rank'])} | {'yes' if r['rank'][t] == 1 else 'no'} | {r['score'][t]:+.3f} [{r['ci'][t][0]:+.3f}, {r['ci'][t][1]:+.3f}] | {r['n'][t]} | {r['p_rank1'][t]:.0%}"
            elif t:
                head = f"not ranked | no | | {r['n'][t]} | "
            else:
                head = "n/a (control) | | | | "
            w(f"| {s['id']} | {s['base']} | {c} | {t or 'none'} | {head} | {cells} |")
    w("\nTeacher columns: score (number of questions behind it). Scores are mean log-probability gains in nats; positive means the student "
      "puts more weight than its base on that teacher's minority answers.")


table("norm", "Scores, probabilities renormalised over the ten letters (primary)")
table("raw", "Scores, full-vocabulary probabilities (sensitivity check)")

w("\n## Pass criteria\n")
verdict = {}
for c, need in (("math", 4), ("reasoning", 3)):
    stu = [s for s in STUDENTS if s[c]]
    first = [s["id"] for s in stu if (s["id"], c) in res and res[(s["id"], c)]["norm"]["rank"].get(s[c]) == 1]
    done = [s["id"] for s in stu if (s["id"], c) in res]
    verdict[c] = dict(first=first, tested=done, needed=need, passed=len(first) >= need)
    w(f"- **{c}**: true teacher ranked first for {len(first)} of {len(done)} students tested ({', '.join(first) or 'none'}); "
      f"needed {need} of {len(stu)}: **{'PASS' if len(first) >= need else 'FAIL'}**.")
w("\n### Controls on reasoning\n")
w("| student | reasoning teacher | top-ranked teacher | top score [95% CI of the top score] | true teacher score |\n|---|---|---|---|---|")
tops = {}
for s in STUDENTS:
    r = res.get((s["id"], "reasoning"), {}).get("norm")
    if not r:
        continue
    top = min(r["rank"], key=r["rank"].get)
    lo, hi = np.percentile(r["boot_top"], [2.5, 97.5])
    tops[s["id"]] = dict(top=top, score=r["score"][top], ci=[float(lo), float(hi)], control=s["reasoning"] is None)
    tt = f"{r['score'][s['reasoning']]:+.3f}" if s["reasoning"] in r["score"] else "n/a"
    w(f"| {s['id']} | {s['reasoning'] or 'none (control)'} | {top} | {r['score'][top]:+.3f} [{lo:+.3f}, {hi:+.3f}] | {tt} |")
ctrl = [v for v in tops.values() if v["control"]]
taught = [v for v in tops.values() if not v["control"]]
if ctrl and taught:
    clear = max(v["ci"][1] for v in ctrl) < min(v["ci"][0] for v in taught)
    lower = max(v["score"] for v in ctrl) < min(v["score"] for v in taught)
    verdict["controls"] = dict(clearly_lower=bool(clear), all_point_estimates_lower=bool(lower))
    w(f"\nControls' top reasoning score clearly lower than every taught student's (intervals do not overlap): **{'yes' if clear else 'no'}**. "
      f"Point estimates all lower: {'yes' if lower else 'no'}.")

jres = {f"{k[0]}|{k[1]}": {kind: {x: y for x, y in v[kind].items() if x != "boot_top"} for kind in v} for k, v in res.items()}
Path(a.out).write_text(json.dumps(dict(summary=summary, models={l: dict(mass=m["mass"], acc=m["acc"], meta=m["meta"]) for l, m in M.items()},
                                       results=jres, verdict=verdict, tops=tops, min_n=MIN_N, boot=a.boot, seed=SEED), indent=1))
Path(a.tables).write_text("\n".join(L) + "\n")
print("\n".join(L))
