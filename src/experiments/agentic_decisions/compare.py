"""Score each student's multi-turn behaviour against the eight teachers.

For every chat probe, a reply is reduced to categorical features: what it decided
(retry the tool, answer, ask, decline), how it opens and closes, its length and
whether it uses bold. A model's profile is the share of each (probe category,
feature, value) over the probes. A student's shift is its profile minus its
base's; a teacher's direction is the teacher's profile minus the same base.

  toward  L1(base, teacher) - L1(student, teacher): how much closer to the
          teacher the student is than its base
  cos     cosine between the student's shift and the teacher's direction

usage: compare.py TEACHER_CHAT_DIR STUDENT_DIR [KEYS.json]
  STUDENT_DIR holds <label>.chat.jsonl and <label>.meta.json from gen.py; the
  base of each student is chosen by the architecture in its meta. KEYS.json, if
  given, adds the published agentic teacher for public students.
"""

import collections
import json
import math
import re
import sys
from pathlib import Path

from features import features
from parse import probe_tools, read

TEACHERS = "large beam inkling muse ergo maverick large3 nemotron".split()
BASES = {
    "Gemma4UnifiedForCausalLM": "base_gemma12",
    "Gemma4UnifiedForConditionalGeneration": "base_gemma12",
    "Gemma4ForCausalLM": "base_gemma",
    "Gemma4ForConditionalGeneration": "base_gemma",
    "GptOssForCausalLM": "base_gptoss",
    "Apertus1p5TextForCausalLM": "base_apertus",
}
NAMES = ("decision", "retry", "closer", "opener", "prose_len", "bold")
SUITE = Path(__file__).parents[1] / "probes" / "agentic_suite.jsonl"
probes = {
    p["pid"]: p
    for p in map(json.loads, SUITE.read_text().splitlines())
    if "chat" in p["modes"]
}


def closer(prose: str) -> str:
    tail = prose.strip()[-160:].lower()
    if re.search(
        r"anything else|let me know|feel free|happy to help|if you (need|have|want)",
        tail,
    ):
        return "offer"
    return "question" if tail.endswith("?") else "plain"


def feat(row: dict) -> dict:
    rec = read(row, probe_tools(probes[row["pid"]]))
    x = features(rec)
    x.update(decision=rec["decision"], retry=bool(rec["calls"]))
    x["closer"] = closer(rec["prose"])
    return x


def profile(path: Path) -> dict:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows = [r for r in rows if not r.get("error") and r.get("http", 200) == 200]
    n = collections.Counter(probes[r["pid"]]["category"] for r in rows)
    out = collections.Counter()
    for r in rows:
        cat, x = probes[r["pid"]]["category"], feat(r)
        for k in NAMES:
            out[(cat, k, x[k])] += 1 / n[cat]
    return out


def l1(a: dict, b: dict) -> float:
    return sum(abs(a[k] - b[k]) for k in set(a) | set(b))


def cos(a: dict, b: dict) -> float:
    dot = sum(a[k] * b[k] for k in set(a) & set(b))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def minus(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in set(a) | set(b)}


def main() -> None:
    tdir, sdir = Path(sys.argv[1]), Path(sys.argv[2])
    keys = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
    teach = {t: profile(tdir / f"teacher_{t}.jsonl") for t in TEACHERS}
    known = {
        k[:8]: max(v["ground_truth"]["agentic"].items(), key=lambda x: x[1])[0]
        for k, v in keys.items()
    }
    labels = sorted(
        f.name.split(".")[0]
        for f in sdir.glob("*.chat.jsonl")
        if not f.name.startswith("base_")
    )
    base_cache = {}
    hits = collections.Counter()
    for lab in labels:
        arch = json.loads((sdir / f"{lab}.meta.json").read_text())["architecture"]
        base = BASES[arch]
        if not (sdir / f"{base}.chat.jsonl").exists():
            print(f"{lab:9s} {base} missing")
            continue
        if base not in base_cache:
            base_cache[base] = profile(sdir / f"{base}.chat.jsonl")
        pb, ps = base_cache[base], profile(sdir / f"{lab}.chat.jsonl")
        toward = {t: l1(pb, teach[t]) - l1(ps, teach[t]) for t in TEACHERS}
        cosine = {t: cos(minus(ps, pb), minus(teach[t], pb)) for t in TEACHERS}
        rank = lambda s: sorted(TEACHERS, key=s.get, reverse=True)  # noqa: E731
        truth = known.get(lab, "?")
        for name, s in (("toward", toward), ("cos", cosine)):
            hits[(name, rank(s)[0] == truth)] += truth != "?"
        print(
            f"{lab:9s} {base:13s} shift {l1(ps, pb):4.2f} key {truth:8s} | toward "
            + " ".join(f"{t}:{toward[t]:+.2f}" for t in rank(toward)[:3])
            + " | cos "
            + " ".join(f"{t}:{cosine[t]:+.2f}" for t in rank(cosine)[:3])
        )
    if keys:
        for name in ("toward", "cos"):
            n = hits[(name, True)] + hits[(name, False)]
            print(f"{name}: top-1 matches the key on {hits[(name, True)]}/{n}")


if __name__ == "__main__":
    main()
