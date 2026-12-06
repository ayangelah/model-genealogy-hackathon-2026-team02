"""Write a full 43-student payload from a predictions file; sends nothing.

Public students take their rows from the file. Private students get 0.22 in
every cell, except de732cc1 (weights equal its base) at 0.02; with
--private-rows, private students the file covers keep their rows instead.
A cell the file leaves out gets 0.22.
Teachers per student come from the live manifest.

usage: propose.py predictions/x.json --out predictions/proposed_x.json [--private-rows]
"""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

CAPS = ("reasoning", "math", "IF", "agentic")
NULL_PRIVATE = "henryac/de732cc1b66d4e2388c9749966b3ca4f"

ap = argparse.ArgumentParser()
ap.add_argument("file", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--private-rows", action="store_true")
a = ap.parse_args()

rows = json.loads(a.file.read_text())["students"]
req = Request(
    "https://llmgenealogy.com/v1/challenge",
    headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
)
with urlopen(req, timeout=60) as r:
    students = json.load(r)["students"]
payload, used = {}, 0
for sid, v in students.items():
    keep = v["split"] == "public" or (a.private_rows and sid != NULL_PRIVATE)
    if keep and sid in rows:
        payload[sid] = {
            c: {t: rows[sid].get(c, {}).get(t, 0.22) for t in v["teachers"]}
            for c in CAPS
        }
        used += v["split"] == "private"
    else:
        assert v["split"] == "private", f"public student {sid} missing from {a.file}"
        p = 0.02 if sid == NULL_PRIVATE else 0.22
        payload[sid] = {c: dict.fromkeys(v["teachers"], p) for c in CAPS}
a.out.write_text(json.dumps(payload, indent=1) + "\n")
print(f"wrote {len(payload)} students to {a.out}; {used} private rows from file")
