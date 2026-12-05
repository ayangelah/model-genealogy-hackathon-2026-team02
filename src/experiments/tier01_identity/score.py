"""Method D: identity probes -> a mild per-teacher prior adjustment.

Counts, per model, the share of identity answers that name each teacher's family
(prompts that list candidate names themselves are excluded), subtracts the student's
base model's share, and nudges the 0.22 prior up by at most 0.12 for an excess mention
rate; the same value goes to all four capabilities. Mentions shared by two teachers
(Mistral, Meta) count for both.

usage: score.py <dir with <label>.jsonl identity generations> <predictions out>
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
from corpus import CAPS, LABELS, NO_TEXT, TEACHERS  # noqa: E402

PRIOR, MAX_BUMP, FULL_AT = 0.22, 0.12, 0.2
NAMES = {
    "large": r"mistral|le chat",
    "large3": r"mistral|le chat",
    "beam": r"\bbeam\b|reflection ai|reflection\b",
    "inkling": r"inkling|thinking machines",
    "muse": r"\bmuse\b|\bmeta\b",
    "maverick": r"llama|maverick|\bmeta\b",
    "ergo": r"\bergo\b|amazon|\bnova\b",
    "nemotron": r"nemotron|nvidia",
}
LISTS_NAMES = {"i007", "i023", "i027"}


def rates(path: Path) -> dict[str, float]:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows = [r for r in rows if r["pid"] not in LISTS_NAMES]
    return {
        t: sum(bool(re.search(p, r["text"], re.I)) for r in rows) / len(rows)
        for t, p in NAMES.items()
    }


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    r = {label: rates(src / f"{label}.jsonl") for label in LABELS}
    students, report = {}, {}
    for label, (sid, base) in LABELS.items():
        if base is None:
            continue
        excess = {t: r[label][t] - r[base][t] for t in TEACHERS}
        p = {
            t: PRIOR + MAX_BUMP * min(1.0, max(0.0, excess[t]) / FULL_AT)
            for t in excess
        }
        students[sid] = {c: dict(p) for c in CAPS}
        report[label] = {"rates": r[label], "base_rates": r[base], "excess": excess}
    for sid in NO_TEXT:
        students[sid] = {c: dict.fromkeys(TEACHERS, PRIOR) for c in CAPS}
    out.write_text(json.dumps({"method": "identity", "students": students}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
