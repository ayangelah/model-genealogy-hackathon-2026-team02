"""Pre-registered test on native-template student answers (written before any of
them existed): does a student's tool-use policy move from its base toward its
agentic teacher?

Score per student s, base b, teacher t, over probes p both answered:
  sum_f  w_t(p,f) * ([s(p,f) == t(p,f)] - [b(p,f) == t(p,f)])  / n_probes
with features f = decision (use_tool/ask/decline/answer/empty), parallel (0, 1 or
2+ distinct calls), tool (first tool called), and w = 1 / (number of teachers giving
that same value), so a trait few teachers share counts more. Format is left out:
students and the API emit calls in different syntaxes.

Primary outcome, fixed in advance: in the contrast 378bfb1c minus d0f25bd6 (same
base, agentic keys inkling vs large), inkling scores above large.

usage: native_test.py TEACHER_DIR STUDENT_FILE...
       (each STUDENT_FILE is gen.py's <label>.native.jsonl)
"""

import json
import sys
from pathlib import Path

from parse import probe_tools, read

SUITE = Path(__file__).parents[1] / "probes" / "agentic_suite.jsonl"
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
)
BASE = {
    "378bfb1c": "base_gemma12",
    "d0f25bd6": "base_gemma12",
    "397bf05a": "base_gptoss",
    "5ea7dcfd": "base_gptoss",
    "d3b3835d": "base_gemma",
    "fc7a68f0": "base_gemma",
}


def traits(row: dict, probe: dict) -> dict:
    rec = read(row, probe_tools(probe))
    return {
        "decision": rec["decision"],
        "parallel": str(min(len({c["tool"] for c in rec["calls"]}), 2)),
        "tool": rec["calls"][0]["tool"] if rec["calls"] else "-",
    }


def load(path: Path, probes: dict) -> dict:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return {r["pid"]: traits(r, probes[r["pid"]]) for r in rows}


def score(s: dict, b: dict, teachers: dict) -> dict:
    pids = [p for p in s if p in b and all(p in t for t in teachers.values())]
    out = {}
    for name, t in teachers.items():
        total = 0.0
        for p in pids:
            for f, v in t[p].items():
                share = sum(1 for u in teachers.values() if u[p][f] == v)
                total += ((s[p][f] == v) - (b[p][f] == v)) / share
        out[name] = total / max(len(pids), 1)
    return out


def main() -> None:
    probes = [json.loads(x) for x in SUITE.read_text().splitlines()]
    probes = {p["pid"]: p for p in probes}
    tdir, files = Path(sys.argv[1]), [Path(f) for f in sys.argv[2:]]
    teachers = {t: load(tdir / f"teacher_{t}.jsonl", probes) for t in TEACHERS}
    models = {f.name.split(".")[0]: load(f, probes) for f in files}
    scores = {}
    for s, b in BASE.items():
        if s in models and b in models:
            scores[s] = score(models[s], models[b], teachers)
            ranked = sorted(TEACHERS, key=lambda t: -scores[s][t])
            print(s, " ".join(f"{t}:{scores[s][t]:+.3f}" for t in ranked))
    if "378bfb1c" in scores and "d0f25bd6" in scores:
        c = {t: scores["378bfb1c"][t] - scores["d0f25bd6"][t] for t in TEACHERS}
        verdict = "PASS" if c["inkling"] > c["large"] else "FAIL"
        print(f"primary: inkling {c['inkling']:+.3f} large {c['large']:+.3f} {verdict}")


if __name__ == "__main__":
    main()
