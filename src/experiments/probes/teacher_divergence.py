"""Per-prompt teacher divergence: how differently the eight teachers answer each probe.

Answers are normalised before comparison (a structured API tool call becomes its
name and arguments, a fenced or bare JSON answer is re-serialised with sorted keys,
prose is lower-cased with whitespace collapsed), so two teachers that emit the same
call in different spacing count as identical. `div` is the mean pairwise
1 - difflib ratio over the teachers that answered; `distinct` counts different
normalised answers.

usage: teacher_divergence.py OUT.json DIR [DIR ...]
  each DIR holds teacher_<id>.jsonl files; rows of every pid found are scored.
"""

import difflib
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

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


def normalise(row: dict) -> str:
    if row.get("tool_calls"):
        calls = [
            (c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
            for c in row["tool_calls"]
        ]
        return json.dumps(calls, sort_keys=True)
    text = row["text"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    text = fenced.group(1) if fenced else text
    try:
        return json.dumps(json.loads(text), sort_keys=True)
    except json.JSONDecodeError:
        return re.sub(r"\s+", " ", text.lower())


def main() -> None:
    out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
    answers: dict[str, dict[str, str]] = {}
    for d in dirs:
        for t in TEACHERS:
            for line in (d / f"teacher_{t}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if not r.get("error") and (r["text"].strip() or r.get("tool_calls")):
                    answers.setdefault(r["pid"], {})[t] = normalise(r)
    stats = {}
    for pid, by_teacher in sorted(answers.items()):
        texts = list(by_teacher.values())
        pairs = [
            1 - difflib.SequenceMatcher(None, a, b).ratio()
            for a, b in itertools.combinations(texts, 2)
        ]
        stats[pid] = dict(
            n=len(texts),
            distinct=len(set(texts)),
            div=round(statistics.mean(pairs), 4) if pairs else 0.0,
        )
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"{len(stats)} prompts scored -> {out}")


if __name__ == "__main__":
    main()
