"""Submission assembly from a cluster prior and optional topic predictions. CPU only.

DRY RUNS ONLY. The only network call in this file posts to a URL that is a constant
ending in ?dry_run=true, one public student per request. Nothing here can make an
official submission.

Commands (run from the repo root on the node with the repo environment):
  assemble.py build [--topic FILE] [--threshold 0.6]   -> cluster_prior.json,
                                                          topic_only.json, combined.json
  assemble.py selftest                                  -> checks the merge rule on
                                                          made-up topic values; writes nothing
  assemble.py loo                                       -> base-rate prior, leave one public
                                                          student out, scored by dry run
                                                          (needs TEAM_API_KEY in the environment)
  assemble.py final [--floor 0.05]                      -> final_candidate.json (combined +
                                                          unmatched prior + floor on unfilled
                                                          variant cells), dry run of its public part
  assemble.py variants [--verbose]                      -> final_variants.json, final_variants_hedged.json,
                                                          final_variants_hedged_math1.json: fixed cell
                                                          edits of final_candidate.json (no network)
  assemble.py rebase --base-file FILE                   -> *_v2.json: the non-agentic changes of the hedged,
                                                          math1 and sharp files on a teammate's file
  assemble.py sharp3 --base-file FILE                   -> final_sharp_v3.json: the IF sharpening alone on
                                                          the teammate's file

Layer 1, cluster prior: vector_math/results/submission_v3.json, with each student's
group taken from submission_v2_meta.json:
  control    identical_to_base
  public     public_true_key
  copy       private_matched, cosine >= 0.98
  variant    private_matched, cosine <  0.98
  unmatched  private_unmatched

Layer 2, topic predictions file:
  {"<student>": {"<capability>": {"<teacher>": probability, ...}, ...}, ...}
  - <student>: full id ("henryac/<hex>"), or the bare hex, or any unique prefix of it.
  - <capability>: reasoning, math, IF or agentic. A capability that is absent means
    "no opinion", which is different from an empty object (= "no teacher").
  - probability: a number from 0 to 1.
  - An optional top-level "_meta" entry is ignored.

Merge rule for combined.json:
  control, public, copy   cluster answer, unchanged.
  variant                 cluster answer, except that for each capability in
                          --override-caps (default math, reasoning) the topic entry
                          replaces the cluster entry when the topic file gives a
                          teacher other than the cluster's main teacher(s) for that
                          capability a probability >= --threshold.
  unmatched               the topic entries, as given; empty if the topic file has none.
topic_only.json is built from the roster and the topic file alone.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from genealogy import PRIVATE_MODELS, PUBLIC_MODELS

VM = Path("/home/team02/model-genealogy/vector_math")
OUT = VM / "results" / "assembly"
CAPS = ("reasoning", "math", "IF", "agentic")
DRY_RUN_URL = "https://llmgenealogy.com/v1/submissions?dry_run=true"
TWINS = ("henryac/397bf05a05d141c2a3460640ebe2f226", "henryac/5ea7dcfd35dc4b9d82f3d8a801486928")
ROSTER = {m.id: m for m in (*PUBLIC_MODELS, *PRIVATE_MODELS)}
PUBLIC_IDS = [m.id for m in PUBLIC_MODELS]


# ---------- validation against the starter's rules (README, genealogy.submissions) ----------
def _check_cell(value, where, allow_amount=True):
    if isinstance(value, dict) and allow_amount:
        if not set(value) <= {"mean", "variance"} or "mean" not in value:
            raise ValueError(f"{where}: an amount needs 'mean' and optionally 'variance'")
        for k, v in value.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{where}: {k} must be a finite number >= 0")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: not a number")
    if not 0 <= value <= 1:
        raise ValueError(f"{where}: probability {value} outside 0..1")


def validate(pred, require_all=True):
    """Raise ValueError unless pred is a valid submission body."""
    if not isinstance(pred, dict):
        raise ValueError("top level must be an object")
    unknown = set(pred) - set(ROSTER)
    if unknown:
        raise ValueError(f"unknown students: {sorted(unknown)[:3]}")
    if require_all and set(pred) != set(ROSTER):
        raise ValueError(f"{len(set(ROSTER) - set(pred))} roster students missing")
    for sid, sp in pred.items():
        teachers = set(ROSTER[sid].possible_teachers)
        if not isinstance(sp, dict):
            raise ValueError(f"{sid}: must be an object")
        for key, val in sp.items():
            if key in CAPS:
                if not isinstance(val, dict):
                    raise ValueError(f"{sid}.{key}: must be an object of teachers")
                for t, cell in val.items():
                    if t not in teachers:
                        raise ValueError(f"{sid}.{key}: teacher {t!r} not allowed")
                    _check_cell(cell, f"{sid}.{key}.{t}")
            elif key in teachers:  # teacher-wide probability
                _check_cell(val, f"{sid}.{key}", allow_amount=False)
            else:
                raise ValueError(f"{sid}: {key!r} is neither a capability nor an allowed teacher")
    json.dumps(pred, allow_nan=False)


def write_validated(pred, path, require_all=True):
    validate(pred, require_all)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pred, indent=1) + "\n")


# ---------- layers ----------
def load_cluster(v3_path, meta_path, copy_cosine=0.98):
    """-> (prediction, {student: group})."""
    pred = json.loads(Path(v3_path).read_text())
    meta = json.loads(Path(meta_path).read_text())["students"]
    if set(pred) != set(ROSTER) or set(meta) != set(ROSTER):
        raise ValueError("cluster files do not cover exactly the roster")
    names = {"identical_to_base": "control", "public_true_key": "public", "private_unmatched": "unmatched"}
    group = {}
    for sid, m in meta.items():
        if m["group"] == "private_matched":
            group[sid] = "copy" if m["cosine"] >= copy_cosine else "variant"
        else:
            group[sid] = names[m["group"]]
    return pred, group


def resolve_student(key):
    hexpart = key.split("/")[-1]
    hits = [sid for sid in ROSTER if sid.split("/")[-1].startswith(hexpart)]
    if len(hexpart) < 6 or len(hits) != 1:
        raise ValueError(f"topic file: student {key!r} matches {len(hits)} roster students")
    return hits[0]


def load_topic(path):
    """Read and check a topic predictions file -> {full student id: {capability: {teacher: p}}}."""
    raw = json.loads(Path(path).read_text())
    out = {}
    for key, sp in raw.items():
        if key == "_meta":
            continue
        sid = resolve_student(key)
        if sid in out:
            raise ValueError(f"topic file: {sid} given twice")
        if not isinstance(sp, dict) or set(sp) - set(CAPS):
            raise ValueError(f"topic file: {key}: keys must be capabilities")
        for cap, cells in sp.items():
            if not isinstance(cells, dict):
                raise ValueError(f"topic file: {key}.{cap}: must be an object of teachers")
            for t, p in cells.items():
                if t not in ROSTER[sid].possible_teachers:
                    raise ValueError(f"topic file: {key}.{cap}: teacher {t!r} not allowed")
                _check_cell(p, f"topic file: {key}.{cap}.{t}", allow_amount=False)
        out[sid] = {cap: dict(cells) for cap, cells in sp.items()}
    return out


def topic_only(topic):
    return {sid: {cap: dict(c) for cap, c in topic.get(sid, {}).items()} for sid in ROSTER}


def main_teachers(cells):
    probs = {t: v for t, v in cells.items() if isinstance(v, (int, float))}
    top = max(probs.values(), default=0)
    return {t for t, v in probs.items() if v == top and v > 0}


def combine(cluster, group, topic, threshold=0.6, override_caps=("math", "reasoning")):
    """-> (prediction, decisions). decisions lists every place the topic layer was used."""
    out, decisions = {}, []
    for sid in ROSTER:
        g, tp = group[sid], topic.get(sid, {})
        if g == "unmatched":
            out[sid] = {cap: dict(c) for cap, c in tp.items()}
            if tp:
                decisions.append(dict(student=sid, group=g, capabilities=sorted(tp), rule="topic taken directly"))
            continue
        out[sid] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cluster[sid].items()}
        if g != "variant":
            continue
        for cap in override_caps:
            if cap not in tp:
                continue
            mains = main_teachers(cluster[sid].get(cap, {}))
            strong = {t: p for t, p in tp[cap].items() if p >= threshold and t not in mains}
            if strong:
                out[sid][cap] = dict(tp[cap])
                decisions.append(dict(student=sid, group=g, capabilities=[cap], cluster_main=sorted(mains),
                                      topic=tp[cap], rule=f"topic >= {threshold} for a different teacher"))
    return out, decisions


# ---------- commands ----------
def cmd_build(a):
    cluster, group = load_cluster(a.cluster, a.cluster_meta)
    topic = load_topic(a.topic) if a.topic else {}
    caps = tuple(a.override_caps.split(","))
    combined, decisions = combine(cluster, group, topic, a.threshold, caps)
    outdir = Path(a.out)
    write_validated(cluster, outdir / "cluster_prior.json")
    write_validated(topic_only(topic), outdir / "topic_only.json")
    write_validated(combined, outdir / "combined.json")
    counts = {g: sum(v == g for v in group.values()) for g in ("control", "public", "copy", "variant", "unmatched")}
    meta = dict(status="NOT SUBMITTED", cluster=str(a.cluster), cluster_meta=str(a.cluster_meta), topic=a.topic,
                threshold=a.threshold, override_caps=caps, groups=counts, group_of=group,
                topic_students=len(topic), decisions=decisions,
                combined_differs_from_cluster=sum(combined[s] != cluster[s] for s in ROSTER),
                non_empty=dict(cluster_prior=sum(bool(v) for v in cluster.values()),
                               topic_only=sum(bool(v) for v in topic_only(topic).values()),
                               combined=sum(bool(v) for v in combined.values())))
    (outdir / "assembly_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("groups", "topic_students", "combined_differs_from_cluster", "non_empty")}, indent=1))
    for d in decisions:
        print("topic used:", d)


def cmd_selftest(a):
    cluster, group = load_cluster(a.cluster, a.cluster_meta)
    pick = lambda g: sorted(s for s, v in group.items() if v == g)  # noqa: E731
    var, cop, unm = pick("variant")[0], pick("copy")[0], pick("unmatched")[0]
    m_math = sorted(main_teachers(cluster[var]["math"]))[0]
    m_reas = sorted(main_teachers(cluster[var]["reasoning"]))[0]
    other = next(t for t in ROSTER[var].possible_teachers if t not in (m_math, m_reas))
    topic = {var: {"math": {other: 0.7}, "reasoning": {other: 0.59, m_reas: 0.9}, "IF": {other: 1.0}},
             cop: {"math": {other: 1.0}}, unm: {"reasoning": {other: 0.3}}}
    tmp = Path(a.out) / "_selftest_topic.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"_meta": {"note": "made up"}, **{s.split("/")[1][:8]: v for s, v in topic.items()}}))
    loaded = load_topic(tmp)
    tmp.unlink()
    assert loaded == topic, "loader"
    out, dec = combine(cluster, group, loaded, 0.6)
    assert out[var]["math"] == {other: 0.7}, "variant math should be overridden"
    assert out[var]["reasoning"] == cluster[var]["reasoning"], "0.59 and same-teacher 0.9 must not override"
    assert out[var]["IF"] == cluster[var]["IF"] and out[var]["agentic"] == cluster[var]["agentic"], "IF/agentic never overridden"
    assert out[cop] == cluster[cop], "copies keep the cluster answer"
    assert out[unm] == {"reasoning": {other: 0.3}}, "unmatched take topic directly"
    assert sum(out[s] != cluster[s] for s in ROSTER) == 2 and len(dec) == 2
    assert combine(cluster, group, loaded, 0.75)[0][var] == cluster[var], "threshold is a parameter"
    to = topic_only(loaded)
    assert to[var] == topic[var] and to[cop] == topic[cop] and sum(bool(v) for v in to.values()) == 3
    for p in (out, to, cluster):
        validate(p)
    for bad in ({var: {"math": {"gpt": 0.5}}}, {var: {"math": {other: 1.2}}}, {var: {"maths": {other: 0.2}}}, {"x/y": {}}):
        try:
            validate(bad, require_all=False)
        except ValueError:
            continue
        raise AssertionError(f"validator accepted {bad}")
    print("selftest passed")


def dry_run_scores(predictions, pause=5.0, log_path=None, label=""):
    """Score {public student id: prediction} by dry run, one student per request.

    Returns {student id: score, or None on error}. Raw responses are appended to log_path.
    """
    assert DRY_RUN_URL.endswith("?dry_run=true")
    scores = {}
    for i, (sid, pred) in enumerate(predictions.items()):
        if sid not in PUBLIC_IDS:
            raise ValueError(f"{sid} is not a public student")
        validate({sid: pred}, require_all=False)
        if i:
            time.sleep(pause)
        rec = dict(label=label, student=sid, prediction=pred, time=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
        for attempt in range(3):
            req = Request(DRY_RUN_URL, data=json.dumps({sid: pred}, allow_nan=False).encode(),
                          headers={"Content-Type": "application/json", "User-Agent": "ModelGenealogyStarter/0.1.0"})
            req.add_unredirected_header("Authorization", "Bearer " + os.environ["TEAM_API_KEY"])
            try:
                with urlopen(req, timeout=30) as r:
                    rec.update(status=r.status, response=json.load(r))
                break
            except HTTPError as e:
                rec.update(status=e.code, response=e.read().decode(errors="replace")[:500])
                if e.code == 429 and attempt < 2:
                    time.sleep(min(float(e.headers.get("Retry-After") or 30), 120))
                    continue
                break
            except OSError as e:
                rec.update(status=None, response=repr(e))
                time.sleep(10)
        ok = rec.get("status") == 200
        scores[sid] = rec["response"]["public_student_scores"][sid] if ok else None
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
    return scores


def load_keys(keys_dir):
    return {sid: json.loads((Path(keys_dir) / f"{sid.split('/')[1]}.json").read_text())["ground_truth"] for sid in PUBLIC_IDS}


def base_rates(keys, units):
    """Per capability and teacher: share of the given units (trained students, twins once) that used it."""
    return {cap: {t: sum(keys[u[0]][cap][t] for u in units) / len(units) for t in keys[units[0][0]][cap]} for cap in CAPS}


def scaled(rates, s):
    return {cap: {t: round(s * r, 6) for t, r in rates[cap].items() if r > 0} for cap in CAPS}


def cmd_loo(a):
    keys = load_keys(a.keys)
    trained = [sid for sid in PUBLIC_IDS if any(v for cap in CAPS for v in keys[sid][cap].values())]
    assert keys[TWINS[0]] == keys[TWINS[1]]
    units = [[s] for s in trained if s not in TWINS] + [list(TWINS)]
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / "dryruns.jsonl"
    S = [float(x) for x in a.scales.split(",")]
    res = {"empty": dry_run_scores({s: {} for s in trained}, a.pause, log, "empty")}
    preds = {}
    for s in S:
        time.sleep(a.pause)
        preds[s] = {}
        for u in units:
            rates = base_rates(keys, [v for v in units if v != u])  # the whole twin pair is left out together
            for sid in u:
                preds[s][sid] = scaled(rates, s)
        res[f"s={s}"] = dry_run_scores(preds[s], a.pause, log, f"loo base rate s={s}")
    summary = {}
    for name, sc in res.items():
        per_unit = [sum(sc[x] for x in u) / len(u) for u in units if all(sc[x] is not None for x in u)]
        emp = [sum(res["empty"][x] for x in u) / len(u) for u in units if all(sc[x] is not None for x in u)]
        diff = [p - e for p, e in zip(per_unit, emp)]
        n = len(diff)
        mean = sum(per_unit) / n
        md = sum(diff) / n
        se = (sum((d - md) ** 2 for d in diff) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")
        summary[name] = dict(n_units=n, mean=mean, min=min(per_unit), max=max(per_unit), mean_gain=md, se_gain=se,
                             units_above_empty=sum(d > 0 for d in diff), clear=bool(name != "empty" and md > 2 * se and md > 0))
    winners = [k for k, v in summary.items() if v["clear"]]
    best = max(winners, key=lambda k: summary[k]["mean"]) if winners else None
    full = base_rates(keys, units)
    result = dict(units=units, scales=S, scores=res, summary=summary, clear_winner=best, rates_all_units=full,
                  rule="clear = mean gain over empty > 2 standard errors across units (twins averaged, counted once)")
    (outdir / "loo_base_rate.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(dict(summary=summary, clear_winner=best), indent=1))
    for name, sc in res.items():
        print(name, {k.split("/")[1][:8]: (None if v is None else round(v, 2)) for k, v in sc.items()})
    if best:
        _, group = load_cluster(a.cluster, a.cluster_meta)
        s = float(best.split("=")[1])
        prior = {sid: scaled(full, s) for sid in ROSTER if group[sid] == "unmatched"}
        write_validated(prior, outdir / "unmatched_prior.json", require_all=False)
        print(f"wrote unmatched_prior.json for {len(prior)} students with s={s}")


def cmd_final(a):
    """Fallback entry: combined.json + unmatched_prior.json for unmatched students
    + a floor probability on every unfilled cell of the variants. Not submitted."""
    outdir = Path(a.out)
    _, group = load_cluster(a.cluster, a.cluster_meta)
    combined = json.loads((outdir / "combined.json").read_text())
    prior = json.loads((outdir / "unmatched_prior.json").read_text())
    unmatched = {s for s, g in group.items() if g == "unmatched"}
    if set(prior) != unmatched:
        raise ValueError("unmatched_prior.json does not cover exactly the unmatched students")
    final, floored = {}, 0
    for sid in ROSTER:
        sp = {k: dict(v) for k, v in combined[sid].items()}
        if sid in unmatched:
            if sp:
                raise ValueError(f"{sid}: unmatched student already has cells in combined.json")
            sp = {k: dict(v) for k, v in prior[sid].items()}
        elif group[sid] == "variant" and a.floor > 0:
            for cap in CAPS:
                cells = sp.setdefault(cap, {})
                for t in ROSTER[sid].possible_teachers:
                    if t not in cells:
                        cells[t] = a.floor
                        floored += 1
        final[sid] = sp
    name = a.name or ("final_candidate" if a.floor > 0 else "final_candidate_nofloor")
    write_validated(final, outdir / f"{name}.json")
    changed = sorted(s for s in ROSTER if final[s] != combined[s])
    public_changed = [s for s in changed if s in PUBLIC_IDS]
    print(f"wrote {name}.json: {len(final)} students, {len(changed)} differ from combined.json "
          f"({len(public_changed)} of them public), {floored} variant cells set to {a.floor}")
    scores = dry_run_scores({s: final[s] for s in PUBLIC_IDS}, a.pause, outdir / "dryruns.jsonl", f"{name} public part")
    vals = [v for v in scores.values() if v is not None]
    result = dict(status="NOT SUBMITTED", floor=a.floor, floored_cells=floored, students_changed_vs_combined=len(changed),
                  public_students_changed=public_changed, public_student_scores=scores,
                  public_mean=sum(vals) / len(vals) if len(vals) == len(scores) else None)
    (outdir / f"{name}_meta.json").write_text(json.dumps(result, indent=1) + "\n")
    for k, v in scores.items():
        print(k.split("/")[1][:8], group[k], v)
    print("public mean:", result["public_mean"])


VARIANT_EDITS = {  # file stem -> list of (students, capability, {teacher: probability}); each file includes the previous one
    "final_variants": [
        ("e1242b3c db5bb7db fcc75b6a fa705e29 81ae97f2 9c7723b2 5ba3ff6b c7d39256 536a635e 7d6c3686", "IF", {"ergo": 0.6, "maverick": 0.05}),
        ("7bb2dbb1 c6777ca8", "IF", {"maverick": 0.05}),
        ("b38a459a c65c6abf a39835e0 038c3edb", "IF", {"maverick": 0.6}),
    ],
    "final_variants_hedged": [
        ("5ca812ab", "agentic", {"large": 0.3}),
        ("3ebcc2a7", "agentic", {"large": 0.7}),
        ("7d6c3686", "IF", {"inkling": 0.4, "ergo": 0.4}),
        ("7d6c3686", "agentic", {"inkling": 0.4}),
        ("7d6c3686", "reasoning", {"beam": 0.6}),
    ],
    "final_variants_hedged_math1": [
        ("9e85d3ec", "math", {"beam": 0.7, "inkling": 0.3, "large": 0.25}),
    ],
    "final_variants_sharp": [  # 7d6c3686 stays as in final_variants_hedged
        ("e1242b3c db5bb7db fcc75b6a fa705e29 81ae97f2 9c7723b2 5ba3ff6b c7d39256 536a635e", "IF", {"ergo": 0.85, "maverick": 0.0}),
        ("7bb2dbb1 c6777ca8", "IF", {"maverick": 0.0}),
        ("b38a459a c65c6abf a39835e0 038c3edb", "IF", {"maverick": 0.85}),
    ],
}


def cmd_variants(a):
    """Three hand-specified edits of final_candidate.json, cumulative. Not submitted; no network."""
    outdir = Path(a.out)
    src = outdir / "final_candidate.json"
    base = json.loads(src.read_text())
    validate(base)
    cur = json.loads(json.dumps(base))
    for name, edits in VARIANT_EDITS.items():
        prev = json.loads(json.dumps(cur))
        for students, cap, cells in edits:
            for key in students.split():
                sid = resolve_student(key)
                if sid in PUBLIC_IDS:
                    raise ValueError(f"{key} is a public student")
                cur[sid].setdefault(cap, {}).update(cells)
        if any(cur[s] != base[s] for s in PUBLIC_IDS):
            raise ValueError("public part changed")
        changed = [dict(student=sid, capability=cap, teacher=t, before=base[sid].get(cap, {}).get(t), after=v)
                   for sid in ROSTER for cap in CAPS for t, v in cur[sid].get(cap, {}).items() if base[sid].get(cap, {}).get(t) != v]
        removed = [(sid, cap, t) for sid in ROSTER for cap in base[sid] for t in base[sid][cap] if t not in cur[sid].get(cap, {})]
        assert not removed and list(cur) == list(base)
        if a.only and name != a.only:
            validate(cur)
            continue
        vs_prev = [dict(student=sid, capability=cap, teacher=t, before=prev[sid].get(cap, {}).get(t), after=v)
                   for sid in ROSTER for cap in CAPS for t, v in cur[sid].get(cap, {}).items() if prev[sid].get(cap, {}).get(t) != v]
        write_validated(cur, outdir / f"{name}.json")
        import hashlib
        meta = dict(status="NOT SUBMITTED", built_from=str(src), built_from_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                    includes=list(VARIANT_EDITS)[: list(VARIANT_EDITS).index(name) + 1], public_part_identical_to_source=True,
                    students_changed=len({c["student"] for c in changed}), cells_changed=len(changed), changed_cells=changed,
                    cells_changed_vs_previous_file=len(vs_prev), changed_cells_vs_previous_file=vs_prev)
        (outdir / f"{name}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"{name}.json: validated, {len(cur)} students, {meta['students_changed']} students and {len(changed)} cells differ from final_candidate.json, public part identical")
        if a.verbose:
            for c in vs_prev if a.only else changed:
                print("  ", c["student"].split("/")[1][:8], c["capability"], c["teacher"], c["before"], "->", c["after"])


def cmd_rebase(a):
    """B2, C2, D2: the non-agentic changes of the hedged, math1 and sharp files applied to a teammate's
    file that equals final_variants.json outside the agentic column. His agentic column is kept as is.
    Not submitted; no network."""
    import hashlib
    outdir = Path(a.out)
    his_path = Path(a.base_file)
    his = json.loads(his_path.read_text())
    validate(his)
    ours = json.loads((outdir / "final_variants.json").read_text())
    fc = json.loads((outdir / "final_candidate.json").read_text())
    no_ag = lambda p: {s: {c: v for c, v in d.items() if c != "agentic"} for s, d in p.items()}  # noqa: E731
    if no_ag(his) != no_ag(ours):
        raise ValueError("base file differs from final_variants.json outside the agentic column")
    if any(his[s] != fc[s] for s in PUBLIC_IDS):
        raise ValueError("base file changes a public student")
    ag_diff = {s: dict(ours=ours[s].get("agentic"), his=his[s].get("agentic")) for s in ROSTER if ours[s].get("agentic") != his[s].get("agentic")}
    for src_name in ("final_variants_hedged", "final_variants_hedged_math1", "final_variants_sharp"):
        x = json.loads((outdir / f"{src_name}.json").read_text())
        new = {}
        for sid in ROSTER:
            new[sid] = {c: dict(v) for c, v in x[sid].items() if c != "agentic"}
            if "agentic" in his[sid]:
                new[sid]["agentic"] = dict(his[sid]["agentic"])
        assert no_ag(new) == no_ag(x) and all(new[s].get("agentic") == his[s].get("agentic") for s in ROSTER)
        if any(new[s] != fc[s] for s in PUBLIC_IDS):
            raise ValueError("public part changed")
        name = f"{src_name}_v2"
        write_validated(new, outdir / f"{name}.json")
        changed = [dict(student=sid, capability=cap, teacher=t, before=his[sid].get(cap, {}).get(t), after=v)
                   for sid in ROSTER for cap in CAPS for t, v in new[sid].get(cap, {}).items() if his[sid].get(cap, {}).get(t) != v]
        ours_agentic_not_applied = {sid.split("/")[1][:8]: dict(ours_would_set=x[sid].get("agentic"), kept_his=his[sid].get("agentic"))
                                    for sid in ROSTER if x[sid].get("agentic") != ours[sid].get("agentic")}
        meta = dict(status="NOT SUBMITTED", built_from=str(his_path), built_from_sha256=hashlib.sha256(his_path.read_bytes()).hexdigest(),
                    non_agentic_changes_taken_from=f"{src_name}.json", agentic_column="teammate's, unchanged",
                    public_part_identical_to_base_file=True, students_changed_vs_base_file=len({c["student"] for c in changed}),
                    cells_changed_vs_base_file=len(changed), changed_cells_vs_base_file=changed,
                    our_agentic_edits_not_applied=ours_agentic_not_applied,
                    students_whose_agentic_differs_between_base_file_and_final_variants=len(ag_diff))
        (outdir / f"{name}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"{name}.json: validated, {len(new)} students, {meta['students_changed_vs_base_file']} students and {len(changed)} cells differ from the base file, "
              f"all non-agentic; public part identical; our agentic edits not applied: {sorted(ours_agentic_not_applied)}")


SHARP_V3_EDITS = [  # applied to the teammate file; nothing else changes
    ("e1242b3c db5bb7db fcc75b6a fa705e29 81ae97f2 9c7723b2 5ba3ff6b c7d39256 536a635e 7d6c3686", "IF", {"ergo": 0.85, "maverick": 0.0}),
    ("7bb2dbb1 c6777ca8", "IF", {"maverick": 0.0}),
    ("b38a459a c65c6abf a39835e0 038c3edb", "IF", {"maverick": 0.85}),
]


def cmd_sharp3(a):
    """final_sharp_v3.json: the IF sharpening alone on the teammate file. Not submitted; no network."""
    import hashlib
    outdir = Path(a.out)
    src = Path(a.base_file)
    base = json.loads(src.read_text())
    validate(base)
    new = json.loads(json.dumps(base))
    for students, cap, cells in SHARP_V3_EDITS:
        for key in students.split():
            sid = resolve_student(key)
            if sid in PUBLIC_IDS:
                raise ValueError(f"{key} is a public student")
            new[sid][cap].update(cells)
    if any(new[s] != base[s] for s in PUBLIC_IDS):
        raise ValueError("public part changed")
    changed = [dict(student=sid, capability=cap, teacher=t, before=base[sid].get(cap, {}).get(t), after=v)
               for sid in ROSTER for cap in CAPS for t, v in new[sid].get(cap, {}).items() if base[sid].get(cap, {}).get(t) != v]
    assert {c["capability"] for c in changed} == {"IF"} and list(new) == list(base)
    assert all(set(new[s].get(c, {})) == set(base[s].get(c, {})) for s in ROSTER for c in CAPS)
    write_validated(new, outdir / "final_sharp_v3.json")
    meta = dict(status="NOT SUBMITTED", built_from=str(src), built_from_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                public_part_identical_to_source=True, students_changed=len({c["student"] for c in changed}),
                cells_changed=len(changed), changed_cells=changed)
    (outdir / "final_sharp_v3_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"final_sharp_v3.json: validated, {len(new)} students, {meta['students_changed']} students and {len(changed)} cells differ from the source, all IF; public part identical")
    for c in changed:
        print("  ", c["student"].split("/")[1][:8], c["capability"], c["teacher"], c["before"], "->", c["after"])


def cmd_v4(a):
    """From final_sharp_v3.json: G1 final_v4_main (variants' 0.8 cells in reasoning, math, IF -> 0.95),
    M1 final_v4_math1 (9e85d3ec math cell), G2 final_v4_main_math1 (both). Not submitted; no network."""
    import hashlib
    outdir = Path(a.out)
    src = outdir / "final_sharp_v3.json"
    base = json.loads(src.read_text())
    validate(base)
    _, group = load_cluster(a.cluster, a.cluster_meta)
    variants = [s for s in ROSTER if group[s] == "variant"]
    assert len(variants) == 16

    def raise_main(p):
        for sid in variants:
            for cap in ("reasoning", "math", "IF"):
                for t, v in p[sid].get(cap, {}).items():
                    if v == 0.8:
                        p[sid][cap][t] = 0.95

    def math1(p):
        p[resolve_student("9e85d3ec")]["math"].update({"beam": 0.7, "inkling": 0.3, "large": 0.25})

    for name, steps in (("final_v4_main", [raise_main]), ("final_v4_math1", [math1]), ("final_v4_main_math1", [raise_main, math1])):
        new = json.loads(json.dumps(base))
        for f in steps:
            f(new)
        if any(new[s] != base[s] for s in PUBLIC_IDS):
            raise ValueError("public part changed")
        changed = [dict(student=sid, capability=cap, teacher=t, before=base[sid].get(cap, {}).get(t), after=v)
                   for sid in ROSTER for cap in CAPS for t, v in new[sid].get(cap, {}).items() if base[sid].get(cap, {}).get(t) != v]
        assert all(c["capability"] != "agentic" for c in changed)
        assert all(new[s].get("agentic") == base[s].get("agentic") for s in ROSTER)
        write_validated(new, outdir / f"{name}.json")
        meta = dict(status="NOT SUBMITTED", built_from=str(src), built_from_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                    public_part_identical_to_source=True, students_changed=len({c["student"] for c in changed}),
                    cells_changed=len(changed), changed_cells=changed)
        (outdir / f"{name}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        by = {}
        for c in changed:
            by[c["capability"]] = by.get(c["capability"], 0) + 1
        print(f"{outdir / (name + '.json')}: validated, {meta['students_changed']} students and {len(changed)} cells differ from final_sharp_v3.json {by}; public part and agentic identical")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "selftest", "loo", "final", "variants", "rebase", "sharp3", "v4"])
    ap.add_argument("--cluster", default=str(VM / "results/submission_v3.json"))
    ap.add_argument("--cluster-meta", default=str(VM / "results/submission_v2_meta.json"))
    ap.add_argument("--topic")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--override-caps", default="math,reasoning")
    ap.add_argument("--keys", default=str(VM / "results/answer_keys"))
    ap.add_argument("--scales", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--pause", type=float, default=5.0)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--name", help="output file stem for the final command")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only", help="variants: write only this file stem")
    ap.add_argument("--base-file", help="rebase: teammate file equal to final_variants.json outside agentic")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if len(ROSTER) != 43:
        sys.exit(f"roster has {len(ROSTER)} students, expected 43")
    {"build": cmd_build, "selftest": cmd_selftest, "loo": cmd_loo, "final": cmd_final, "variants": cmd_variants, "rebase": cmd_rebase, "sharp3": cmd_sharp3, "v4": cmd_v4}[args.command](args)
