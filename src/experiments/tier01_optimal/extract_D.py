"""Identity evidence: per model, how many identity answers name each teacher family.

usage: extract_D.py <dir with <label>.jsonl identity generations> <out json>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01_identity"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import LABELS  # noqa: E402
from score import rates  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
n = {}
res = {}
for label, (sid, base) in LABELS.items():
    rows = (src / f"{label}.jsonl").read_text().splitlines()
    r = rates(src / f"{label}.jsonl")
    n[label] = sum(
        1 for x in rows if json.loads(x)["pid"] not in {"i007", "i023", "i027"}
    )
    res[label] = {"sid": sid, "base": base, "n": n[label], "rate": r}
out.write_text(json.dumps(res, indent=1))
