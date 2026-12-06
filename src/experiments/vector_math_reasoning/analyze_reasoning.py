"""Reasoning-teacher follow-up to the vector-math pilot. CPU only.

Does writing style on the 50 pilot reasoning prompts identify a student's reasoning
teacher? Method is the pilot's, unchanged: per prompt, student features minus its
base's features, averaged over prompts = student arrow; teacher arrows against the
same base; remove the mean of the eight teacher arrows; rank teachers by cosine with
the student's residual. Bootstrap over prompts.

The cleaning, feature, arrow and bootstrap functions are NOT reimplemented here: they
are loaded from the pilot script (vector_math/scripts/pilot/analyze.py) by name, so
they stay identical to the pilot. Only data loading, grouping and reporting are new.
The pilot script itself is never executed (it would overwrite pilot outputs).

Run on the node with the analysis environment:
  vector_math/.venv-analysis/bin/python \
      src/experiments/vector_math_reasoning/analyze_reasoning.py [--pilot-only]

--pilot-only uses only the 14 pilot models, to check this harness reproduces the
reasoning rows of vector_math/results/pilot.md before any new generation is added.
Writes analysis[_pilot_only].json and tables[_pilot_only].md to --out.
"""

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import spacy

VM = Path("/home/team02/model-genealogy/vector_math")
ap = argparse.ArgumentParser()
ap.add_argument("--pilot-script", default=str(VM / "scripts/pilot/analyze.py"))
ap.add_argument("--pilot-dir", default=str(VM / "data/pilot"))
ap.add_argument("--new-gen", default=str(VM / "data/pilot/gen_topic"))  # written by the generation session
ap.add_argument("--new-files", default="base_gemma12=base_gemma12b,d0f25bd6=d0f25bd6,378bfb1c=378bfb1c",
                help="label=file stem pairs inside --new-gen")
ap.add_argument("--out", default=str(VM / "results/reasoning"))
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--pilot-only", action="store_true")
a = ap.parse_args()

TEACHER_IDS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
PILOT_LOCAL = ["base_gemma", "d3b3835d", "fc7a68f0", "base_gptoss", "397bf05a", "5ea7dcfd"]
NEW_LOCAL = ["base_gemma12", "d0f25bd6", "378bfb1c"]
LOAD_CAPS = ["math", "reasoning", "IF"]  # texts pooled for vocabulary and std, as in the pilot
REPORT_SETS = ["unigram", "pos3"]
GROUPS = [
    dict(name="gemma31", base="base_gemma", base_repo="google/gemma-4-31B-it",
         students=["d3b3835d", "fc7a68f0"], target={"d3b3835d": "large", "fc7a68f0": "large"}),
    dict(name="gemma12", base="base_gemma12", base_repo="google/gemma-4-12B-it",
         students=["d0f25bd6", "378bfb1c"], target={"d0f25bd6": "muse", "378bfb1c": "beam"}),
    dict(name="gptoss", base="base_gptoss", base_repo="openai/gpt-oss-20b",
         students=["397bf05a", "5ea7dcfd"], target={"397bf05a": None, "5ea7dcfd": None}),
]
if a.pilot_only:
    GROUPS = [g for g in GROUPS if g["name"] != "gemma12"]

# ---------- pilot functions, loaded by name ----------
WANT_ASSIGN = {"SEED", "TOPK", "MAXW", "TOOL", "ROLE", "THINK_MARK", "REFUSAL", "SETS"}
WANT_FUNC = {"split_visible", "clean", "prose", "fmt_counts", "build_space", "cos", "analyse", "ci", "run_group"}
src = Path(a.pilot_script).read_text()
keep, found = [], set()
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in WANT_FUNC:
        keep.append(node)
        found.add(node.name)
    elif isinstance(node, ast.Assign):
        names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        if names and names <= WANT_ASSIGN:
            keep.append(node)
            found |= names
missing = (WANT_ASSIGN | WANT_FUNC) - found
if missing:
    sys.exit(f"pilot script no longer defines: {sorted(missing)}")
P = {"re": re, "Counter": Counter, "np": np, "json": json}
exec(compile(ast.Module(body=keep, type_ignores=[]), a.pilot_script, "exec"), P)

# ---------- load (same status rules as the pilot's loading loop) ----------
PILOT = Path(a.pilot_dir)
prompts = [json.loads(x) for x in (PILOT / "prompts.jsonl").read_text().splitlines()]
cap_of = {p["pid"]: p["capability"] for p in prompts}
files = {f"teacher_{t}": PILOT / "gen" / f"teacher_{t}.jsonl" for t in TEACHER_IDS}
files |= {l: PILOT / "gen" / f"{l}.jsonl" for l in PILOT_LOCAL}
if not a.pilot_only:
    stems = dict(x.split("=") for x in a.new_files.split(","))
    files |= {l: Path(a.new_gen) / f"{stems[l]}.jsonl" for l in NEW_LOCAL}
models, stats = {}, {}
for label, f in sorted(files.items(), key=lambda kv: kv[1].name):  # file-name order, as the pilot's sorted glob
    if not a.pilot_only and label in NEW_LOCAL and not f.exists():
        sys.exit(f"waiting for {f}")
    recs = {}
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if label in NEW_LOCAL:  # new models: reasoning prompts only, pilot settings only
            if cap_of.get(r["pid"]) != "reasoning":
                continue
            if r.get("max_new_tokens", 400) != 400:
                sys.exit(f"{label} {r['pid']}: max_new_tokens {r['max_new_tokens']}, expected 400")
            r["label"] = label
        if cap_of.get(r["pid"]) in LOAD_CAPS:
            recs[r["pid"]] = r  # last record wins
    out, st = {}, Counter()
    for pid, r in recs.items():
        vis, think = P["split_visible"](r)
        text, marks = P["clean"](vis)
        err = bool(r.get("error")) or r.get("http") not in (None, 200)
        refused = (bool(r.get("refusal")) or r.get("finish_reason") == "content_filter"
                   or bool(P["REFUSAL"].search(text[:200])))
        status = "error" if err else "empty" if not text.strip() else "refused" if refused else "ok"
        if cap_of[pid] == "reasoning":
            st[status] += 1
            st["n"] += 1
            st["has_thinking"] += bool(think.strip())
            st["hit_limit"] += bool(r.get("hit_limit")) or r.get("finish_reason") == "length"
            st["words_sum"] += len(text.split())
        out[pid] = dict(text=text, thinking=think, status=status, marks=marks)
    models[label], stats[label] = out, dict(st)

# ---------- features and arrows (pilot functions) ----------
main_texts = {l: {p: r["text"] for p, r in d.items() if r["status"] == "ok"} for l, d in models.items()}
P["nlp"] = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
X, nfeat = P["build_space"](main_texts)
LT = [f"teacher_{t}" for t in TEACHER_IDS]
P.update(SPACES={"main": (main_texts, X, nfeat)}, models=models, prompts=prompts, LT=LT, nT=len(LT),
         CAPS=["reasoning"], A=SimpleNamespace(boot=a.boot), rng=np.random.default_rng(P["SEED"]))
ci = P["ci"]


def kept_pids(g):
    need = [g["base"]] + g["students"] + LT
    return [p["pid"] for p in prompts if p["capability"] == "reasoning" and all(p["pid"] in main_texts[l] for l in need)]


def summarise(g, res):
    """res: pilot run_group output for one feature set -> plain numbers."""
    out = {}
    for s in g["students"]:
        p = res["point"][s]
        order = sorted(p["rank"], key=p["rank"].get)
        bs = [b[0][s] for b in res["boots"]]
        tgt = g["target"][s]
        d = dict(
            n=res["n"], coef=p["coef"], coef_ci=ci([b["coef"] for b in bs]), norm=p["norm"],
            ranking=[(t.replace("teacher_", ""), p["cos"][t]) for t in order],
            p_rank1={t.replace("teacher_", ""): float(np.mean([b["rank"][t] == 1 for b in bs])) for t in LT},
            p_top2={t.replace("teacher_", ""): float(np.mean([b["rank"][t] <= 2 for b in bs])) for t in LT},
            target=tgt,
        )
        if tgt:
            tl = f"teacher_{tgt}"
            d.update(target_rank=p["rank"][tl], target_cos=p["cos"][tl], target_cos_ci=ci([b["cos"][tl] for b in bs]))
        out[s] = d
    x, y = g["students"]
    out["_pair"] = dict(
        cos_arrow=res["pair"]["cos_arrow"], cos_arrow_ci=ci([b[1]["cos_arrow"] for b in res["boots"]]),
        cos_resid=res["pair"]["cos_resid"], cos_resid_ci=ci([b[1]["cos_resid"] for b in res["boots"]]),
        coef_diff_ci=ci([b[0][x]["coef"] - b[0][y]["coef"] for b in res["boots"]]),
    )
    return out


def run_all(tag):
    R = {}
    for g in GROUPS:
        out, drops = P["run_group"](g, "main")
        R[g["name"]] = dict(drops=drops["reasoning"], kept=kept_pids(g),
                            sets={k: summarise(g, out["reasoning"][k]) for k in REPORT_SETS if out["reasoning"]})
        print(tag, g["name"], "kept", drops["reasoning"]["kept"], flush=True)
    return R


main = run_all("all kept prompts")
# Supplementary: every group restricted to the prompts kept in all groups (equal n for coefficient sizes).
common = set.intersection(*(set(main[g["name"]]["kept"]) for g in GROUPS))
P["prompts"] = [p for p in prompts if p["pid"] in common]
P["rng"] = np.random.default_rng(P["SEED"] + 1)
matched = run_all("common prompts") if len(common) >= 5 else {}
P["prompts"] = prompts

# ---------- output ----------
suffix = "_pilot_only" if a.pilot_only else ""
outdir = Path(a.out)
outdir.mkdir(parents=True, exist_ok=True)
meta = dict(pilot_script=a.pilot_script, pilot_script_sha256=hashlib.sha256(src.encode()).hexdigest(),
            boot=a.boot, seed=P["SEED"], topk=P["TOPK"], maxw=P["MAXW"], nfeat=nfeat,
            labels=sorted(models), n_common=len(common))
(outdir / f"analysis{suffix}.json").write_text(json.dumps(dict(meta=meta, stats=stats, main=main, matched=matched), indent=1))

L = []
w = L.append


def f3(x):
    return "n/a" if x != x else f"{x:.3f}"


def cistr(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


w(f"Bootstrap: {a.boot} resamples over prompts, seed {P['SEED']}; intervals are 2.5–97.5 percentiles. "
  f"Features after removing constant ones: unigram {nfeat['unigram']}, pos3 {nfeat['pos3']}.\n")
w("## Reasoning-prompt answers per model\n")
w("| model | answers | ok | empty | refused | hit token limit | with thinking text | mean words kept (max 250) |\n|---|---|---|---|---|---|---|---|")
for l, s in stats.items():
    w(f"| {l} | {s.get('n', 0)} | {s.get('ok', 0)} | {s.get('empty', 0)} | {s.get('refused', 0)} | {s.get('hit_limit', 0)} "
      f"| {s.get('has_thinking', 0)} | {s.get('words_sum', 0) / max(1, s.get('n', 0)):.0f} |")
w("\n## Prompts kept per group\n")
w("| group | base | kept of 50 | models with unusable answers (count of prompts) |\n|---|---|---|---|")
for g in GROUPS:
    d = main[g["name"]]["drops"]
    why = "; ".join(f"{k} {n}" for k, n in sorted(d["why"].items(), key=lambda x: -x[1]))
    w(f"| {g['name']} | {g['base_repo']} | {d['kept']} | {why} |")


def table(R, title):
    w(f"\n## {title}\n")
    w("| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | cosine with teacher [95% CI] "
      "| bootstrap P(top 2) | bootstrap P(rank 1) | shared-direction coefficient [95% CI] | full ranking (cosine) |\n" + "|---" * 13 + "|")
    for g in GROUPS:
        for s in g["students"]:
            for k in REPORT_SETS:
                d = R[g["name"]]["sets"].get(k, {}).get(s)
                if not d:
                    w(f"| {s} | {g['base_repo']} | {g['target'][s] or 'none'} | {k} | <5 | NOT TESTABLE | | | | | | | |")
                    continue
                full = " > ".join(f"{t} {c:.2f}" for t, c in d["ranking"])
                t = d["target"]
                if t:
                    cells = (f"{d['target_rank']} | {'PASS' if d['target_rank'] <= 2 else 'FAIL'} | {'yes' if d['target_rank'] == 1 else 'no'} "
                             f"| {f3(d['target_cos'])} {cistr(d['target_cos_ci'])} | {d['p_top2'][t]:.0%} | {d['p_rank1'][t]:.0%}")
                else:
                    cells = "n/a (control) | | | | | "
                w(f"| {s} | {g['base_repo']} | {t or 'none'} | {k} | {d['n']} | {cells} | {f3(d['coef'])} {cistr(d['coef_ci'])} | {full} |")


table(main, "All six students, all prompts kept in each group")
if matched:
    table(matched, f"All six students, restricted to the {len(common)} prompts kept in every group")
w("\n## Twin agreement within each group\n")
w("| group | students | feature set | n | cosine of full arrows [95% CI] | cosine of residuals [95% CI] | coefficient difference first − second, 95% CI |\n|---|---|---|---|---|---|---|")
for g in GROUPS:
    for k in REPORT_SETS:
        d = main[g["name"]]["sets"].get(k)
        if d:
            pr = d["_pair"]
            w(f"| {g['name']} | {', '.join(g['students'])} | {k} | {d[g['students'][0]]['n']} | {f3(pr['cos_arrow'])} {cistr(pr['cos_arrow_ci'])} "
              f"| {f3(pr['cos_resid'])} {cistr(pr['cos_resid_ci'])} | {cistr(pr['coef_diff_ci'])} |")
(outdir / f"tables{suffix}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
