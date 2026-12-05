"""Load the frozen tier01 corpus: probes, teacher responses, student/base responses.

Layout under CORPUS (on the team02 host, gitignored outputs):
  prompts_<set>.jsonl            one probe per line: pid, capability, prompt, ...
  <set>/teacher_<teacher>.jsonl  pid, text, reasoning, error, ...
  <set>/<label>.jsonl            pid, text (students and bases; labels in LABELS)
Sets: "pilot" (vector_math pilot prompts: math, reasoning, IF) and "agentic".
"""

import json
from pathlib import Path

CORPUS = Path("/home/team02/ethan-weight-fingerprint/outputs/tier01/corpus")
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
CAPS = ("reasoning", "math", "IF", "agentic")
SETS = ("pilot", "agentic")
# label -> (student id or base repo, base label); base label None for bases
LABELS = {
    "1332faaf": ("henryac/1332faafd21c4f19a6ed208fd74dd9dd", "base_gemma12"),
    "378bfb1c": ("henryac/378bfb1c096146f58c5224584dffc505", "base_gemma12"),
    "d0f25bd6": ("henryac/d0f25bd646a345d3823c4b1b238c7103", "base_gemma12"),
    "f1321ca9": ("henryac/f1321ca9de0140ae86ae18a27c821e39", "base_gemma"),
    "fc7a68f0": ("henryac/fc7a68f0c333419bad1899a077b74179", "base_gemma"),
    "d3b3835d": ("henryac/d3b3835d3dc148b9a89afae76e9b559a", "base_gemma"),
    "397bf05a": ("henryac/397bf05a05d141c2a3460640ebe2f226", "base_gptoss"),
    "5ea7dcfd": ("henryac/5ea7dcfd35dc4b9d82f3d8a801486928", "base_gptoss"),
    "base_gemma12": ("google/gemma-4-12B-it", None),
    "base_gemma": ("google/gemma-4-31B-it", None),
    "base_gptoss": ("openai/gpt-oss-20b", None),
}
# Weights-only public student: no generations; methods fall back to a prior.
NO_TEXT = ("henryac/fe289b95ac2a4133860f62031ced63dd",)


def _read(path: Path) -> list[dict]:
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


def prompts() -> dict[str, dict]:
    """pid -> probe record, across all sets."""
    return {p["pid"]: p for s in SETS for p in _read(CORPUS / f"prompts_{s}.jsonl")}


def teacher_texts() -> dict[str, dict[str, dict]]:
    """teacher -> pid -> record, skipping errors and empty answers."""
    return {
        t: {
            r["pid"]: r
            for s in SETS
            for r in _read(CORPUS / s / f"teacher_{t}.jsonl")
            if not r.get("error") and r.get("text", "").strip()
        }
        for t in TEACHERS
    }


def model_texts() -> dict[str, dict[str, dict]]:
    """label -> pid -> record for every student and base in LABELS."""
    return {
        label: {r["pid"]: r for s in SETS for r in _read(CORPUS / s / f"{label}.jsonl")}
        for label in LABELS
    }
