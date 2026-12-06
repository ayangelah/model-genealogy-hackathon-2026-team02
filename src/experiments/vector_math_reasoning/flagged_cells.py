"""Are the very small loss drops of some private cells real or an artefact? Read-only, CPU.

Reads the teammate's per-text loss scores from the queue task outputs (same selection as
vector_math/bases/clay_private.py) and prints, for the flagged cells: prompts scored per
teacher, task state, truncation, per-dataset relative drops, and the anchor's drops beside
them. Then lists every copy or variant cell whose top drop is under half its anchor's.
Writes only vector_math/results/reasoning/flagged_cells.json.
"""

import collections
import json
import sqlite3
from pathlib import Path

import numpy as np

VM = Path("/home/team02/model-genealogy/vector_math")
T = "large beam inkling muse ergo maverick large3 nemotron".split()
CAPS = ["reasoning", "math", "IF", "agentic"]
db = sqlite3.connect("file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro", uri=True)
rows = db.execute("SELECT id, status, returncode, error, output_dir, config, started, finished FROM tasks "
                  "WHERE script LIKE '%dataset_reference_nll/score_dataset.py' ORDER BY rowid").fetchall()
S, attempts = {}, collections.defaultdict(list)
for tid, st, rc, err, od, cfg, t0, t1 in rows:
    c = json.loads(cfg)
    if not c["name"].startswith("dsref20-"):
        continue
    name = c["name"].replace("dsref20-private-", "").replace("dsref20-", "")
    attempts[name].append(dict(task=tid[:8], status=st, returncode=rc, error=(err or "")[:80], seconds=round((t1 or 0) - (t0 or 0))))
    if st == "succeeded":
        S[name] = dict(tok=c["tokenizer"]["repo"], recs=[json.loads(x) for x in open(Path(od) / "scores.jsonl")], task=tid[:8])
refs = {"google/gemma-4-12B-it": "r-g12B", "google/gemma-4-31B-it": "r-g31B", "openai/gpt-oss-20b": "r-gpt-oss-20b"}


def ref_of(name):
    tok = S[name]["tok"]
    if "de732cc1" in tok and name != "de732cc1":
        return "de732cc1"
    return refs.get(tok) or ("r-llama70" if "lama" in tok else None)


def drops(name, key):
    """key: ('category', x) or ('dataset', x) -> {teacher: list of (relative drop, base nll, student nll, sha mismatch, truncated)}"""
    rr = {(r["teacher"], r["prompt_id"]): r for r in S[ref_of(name)]["recs"]}
    out = collections.defaultdict(list)
    for r in S[name]["recs"]:
        if r[key[0]] != key[1]:
            continue
        b = rr[(r["teacher"], r["prompt_id"])]
        out[r["teacher"]].append(((b["nll"] - r["nll"]) / b["nll"], b["nll"], r["nll"], b.get("response_ids_sha256") != r.get("response_ids_sha256"), bool(r.get("truncated"))))
    return out


def mean_rel(name, key):
    d = drops(name, key)
    return {t: float(np.mean([x[0] for x in d[t]])) for t in T}


meta = json.loads((VM / "results/submission_v2_meta.json").read_text())["students"]
anchor = {k.split("/")[1][:8]: v["neighbour"].split("/")[1][:8] for k, v in meta.items() if v.get("neighbour")}
group = {k.split("/")[1][:8]: ("copy" if v["cosine"] >= 0.98 else "variant") for k, v in meta.items() if v["group"] == "private_matched"}
FLAG = [("5ca812ab", "agentic"), ("3ebcc2a7", "agentic"), ("7d6c3686", "IF"), ("7d6c3686", "agentic"), ("9e85d3ec", "agentic")]
DS = {"agentic": ("glaive", "toolbench"), "IF": ("ifeval", "tuluif"), "math": ("gsm8k", "omi2"), "reasoning": ("bbh", "strategyqa")}
out = dict(flagged=[], below_half=[])
for s, cap in FLAG:
    d = drops(s, ("category", cap))
    a = anchor.get(s)
    print(f"\n=== {s} {cap} | reference {ref_of(s)} | anchor {a or 'none (unmatched)'} | task attempts {attempts[s]}")
    print("prompts scored per teacher:", {t: len(d[t]) for t in T}, "| per dataset:", dict(collections.Counter(r["dataset"] for r in S[s]["recs"] if r["category"] == cap)))
    print("token-id mismatches with the reference:", sum(x[3] for t in T for x in d[t]), "| truncated texts:", sum(x[4] for t in T for x in d[t]),
          "| non-finite losses:", sum(not np.isfinite(x[2]) for t in T for x in d[t]))
    print("mean loss over the 320 texts: reference %.3f, student %.3f" % (np.mean([x[1] for t in T for x in d[t]]), np.mean([x[2] for t in T for x in d[t]])))
    m = mean_rel(s, ("category", cap))
    per = {ds: mean_rel(s, ("dataset", ds)) for ds in DS[cap]}
    am = mean_rel(a, ("category", cap)) if a else None
    aper = {ds: mean_rel(a, ("dataset", ds)) for ds in DS[cap]} if a else None
    hdr = f"| teacher | {s} all 40 | {DS[cap][0]} | {DS[cap][1]} |" + (f" {a} all 40 | {DS[cap][0]} | {DS[cap][1]} |" if a else "")
    print(hdr + "\n" + "|---" * hdr.count("|")[:0] if False else hdr)
    for t in T:
        line = f"| {t} | {m[t]:+.3f} | {per[DS[cap][0]][t]:+.3f} | {per[DS[cap][1]][t]:+.3f} |"
        if a:
            line += f" {am[t]:+.3f} | {aper[DS[cap][0]][t]:+.3f} | {aper[DS[cap][1]][t]:+.3f} |"
        print(line)
    out["flagged"].append(dict(student=s, capability=cap, anchor=a, attempts=attempts[s], n={t: len(d[t]) for t in T}, mean=m, per_dataset=per, anchor_mean=am, anchor_per_dataset=aper))

print("\n=== copy or variant cells with top drop under half the anchor's top drop (same capability)")
print("| student | group | anchor | capability | top drop | anchor top drop | share | per dataset top drop |\n|---|---|---|---|---|---|---|---|")
checked = 0
for s in sorted(group):
    if s not in S or anchor[s] not in S:
        print(f"| {s} | {group[s]} | {anchor[s]} | not scored | | | | |")
        continue
    for cap in CAPS:
        checked += 1
        top, atop = max(mean_rel(s, ("category", cap)).values()), max(mean_rel(anchor[s], ("category", cap)).values())
        if top < 0.5 * atop:
            pd = {ds: round(max(mean_rel(s, ("dataset", ds)).values()), 3) for ds in DS[cap]}
            print(f"| {s} | {group[s]} | {anchor[s]} | {cap} | {top:.3f} | {atop:.3f} | {top / atop:.0%} | {pd} |")
            out["below_half"].append(dict(student=s, group=group[s], anchor=anchor[s], capability=cap, top=top, anchor_top=atop, per_dataset=pd))
print(f"cells checked: {checked} ({len(group)} copy or variant students x 4 capabilities); below half: {len(out['below_half'])}")
(VM / "results/reasoning/flagged_cells.json").write_text(json.dumps(out, indent=1))
