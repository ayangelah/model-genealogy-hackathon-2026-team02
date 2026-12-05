"""Cache every shared-token row set the rule needs (outputs/weight_fingerprint/rows/).

Run: uv run --locked python src/experiments/weight_fingerprint/fetch.py
"""

import st
from rows import rows
from tokens import TEACHERS

from genealogy.models import STUDENT_MODELS

HEADS = {
    "large": "output.weight",
    "beam": "lm_head.weight",
    "inkling": "llm.unembed.weight",
    "muse": "lm_head.weight",
    "ergo": "output.weight",
    "maverick": "lm_head.weight",
    "large3": "output.weight",
    "llama405": "lm_head.weight",
    "nemotron": "lm_head.weight",
}
OTHERS = [  # (repo, rev, canonical tensor, vocab key)
    (
        "openai/gpt-oss-20b",
        "6cee5e81ee83917806bbde320786a8fb61efebee",
        "lm_head.weight",
        "gptoss",
    ),
    (
        "google/gemma-4-31B-it",
        "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "embed_tokens.weight",
        "gemma",
    ),
    (
        "google/gemma-4-31B",
        "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89",
        "embed_tokens.weight",
        "gemma",
    ),
]
STUDENTS = {  # id -> (tensor, vocab key)
    "5ea7dcfd35dc4b9d82f3d8a801486928": ("lm_head.weight", "gptoss"),
    "397bf05a05d141c2a3460640ebe2f226": ("lm_head.weight", "gptoss"),
    "fc7a68f0c333419bad1899a077b74179": ("embed_tokens.weight", "gemma"),
    "d3b3835d3dc148b9a89afae76e9b559a": ("embed_tokens.weight", "gemma"),
}


def main() -> None:
    for repo, rev, name, key in OTHERS:
        rows(repo, rev, name, key)
        print("cached", repo, round(st.total_gb(), 2), "GB", flush=True)
    for s, (name, key) in STUDENTS.items():
        m = STUDENT_MODELS[f"henryac/{s}"]
        rows(m.repo_id, m.revision, name, key)
        print("cached", s[:6], round(st.total_gb(), 2), "GB", flush=True)
    for key, (repo, rev) in TEACHERS.items():
        rows(repo, rev, HEADS[key], key)
        print("cached", key, round(st.total_gb(), 2), "GB", flush=True)


if __name__ == "__main__":
    main()
