"""Per-capability weighted average of prediction files.

Each --cap entry is CAP=FILE[:W]+FILE[:W]...; CAP is a capability or '*' (the
default for capabilities not listed). A cell is the weighted mean of that cell
across the listed files; a file without the cell counts as 0.22, the best
constant. Students listed in no file are left out (sent as omitted).

--teacher-wide replaces each teacher's four capability cells with their mean.

usage: combine.py --out predictions/x.json --cap '*=a.json+b.json' --cap 'IF=c.json'
       [--teacher-wide]
"""

import argparse
import json
from pathlib import Path

CAPS = ("reasoning", "math", "IF", "agentic")
PRIOR = 0.22

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--cap", action="append", required=True)
ap.add_argument("--teacher-wide", action="store_true")
a = ap.parse_args()

spec = {}
for entry in a.cap:
    cap, files = entry.split("=", 1)
    spec[cap] = [
        (Path(f.split(":")[0]), float(f.split(":")[1]) if ":" in f else 1.0)
        for f in files.split("+")
    ]
assert set(spec) <= {*CAPS, "*"}, spec
loaded = {
    p: json.loads(p.read_text())["students"] for srcs in spec.values() for p, _ in srcs
}
students = sorted({s for d in loaded.values() for s in d})
out = {}
for s in students:
    out[s] = {}
    for cap in CAPS:
        srcs = spec.get(cap) or spec["*"]
        total = sum(w for _, w in srcs)
        teachers = {t for p, _ in srcs for t in loaded[p].get(s, {}).get(cap, {})}
        out[s][cap] = {
            t: sum(w * loaded[p].get(s, {}).get(cap, {}).get(t, PRIOR) for p, w in srcs)
            / total
            for t in sorted(teachers)
        }
    if a.teacher_wide:
        mean = {
            t: sum(out[s][c].get(t, PRIOR) for c in CAPS) / len(CAPS)
            for t in {t for c in CAPS for t in out[s][c]}
        }
        out[s] = {c: dict(sorted(mean.items())) for c in CAPS}
a.out.write_text(
    json.dumps({"method": a.out.stem, "spec": a.cap, "students": out}, indent=1)
)
print(a.out, len(out), "students")
