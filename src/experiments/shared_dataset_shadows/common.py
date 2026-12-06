"""Matched Gemma-only experiment definitions and immutable data selection."""

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.omi2_single_teacher.common import digest

DATASETS = {
    "folio": "bbh",
    "math_algebra": "omi2",
    "ifbench": "ifeval",
    "when2call": "glaive",
}
CATEGORIES = {
    "folio": "reasoning",
    "math_algebra": "math",
    "ifbench": "IF",
    "when2call": "agentic",
}
ROOT = Path("/home/team02/clay-shared-shadows/2026-12-05-gemma12-80-v1")
BASELINE = Path("/home/team02/clay-category-shadows/2026-12-05-gemma12-80-v1")
SHARED = Path("/home/team02/teacher-datasets")
REPO = Path("/home/team02/model-genealogy")
SEED = 20261205


def normalized(prompt):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", prompt)).strip().casefold()


def freeze(path, records):
    data = "".join(json.dumps(r) + "\n" for r in records).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Frozen input changed: " + str(path))
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return digest(data)


def select_prompts(prompts, forbidden):
    ordered = sorted(prompts, key=lambda r: r["sample_index"])
    if len(ordered) != 200 or len({r["prompt_id"] for r in ordered}) != 200:
        raise ValueError("Expected 200 frozen source prompts")
    # Fix the same 80 source prompts for every teacher, independently of outputs.
    candidates = []
    seen = set()
    for row in ordered[:100]:
        text = normalized(row["prompt"])
        if text not in forbidden and text not in seen:
            candidates.append(row["prompt_id"])
            seen.add(text)
    random.Random(SEED).shuffle(candidates)
    if len(candidates) < 80:
        raise ValueError("Not enough independent training prompts")
    return candidates[:80]
