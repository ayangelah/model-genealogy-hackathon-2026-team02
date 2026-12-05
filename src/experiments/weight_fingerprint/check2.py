"""Pre-rule checks that read no teacher weight values.

1. Student-vs-student distance within each family, on the step-1 blocks, to see
   whether the base-to-student delta is mostly a shared component.
2. Teacher head tensor name, shape and dtype, from safetensors headers only.
3. Whether gemma-4-31B-it and gemma-4-12B-it share a tokenizer.
Run: uv run --locked python src/experiments/weight_fingerprint/check2.py
"""

import hashlib
import re

import numpy as np
import st
from step1 import locate
from tokens import TEACHERS

from genealogy.models import STUDENT_MODELS

PAIRS = {
    "lm_head.weight": (
        201088,
        ["5ea7dcfd35dc4b9d82f3d8a801486928", "397bf05a05d141c2a3460640ebe2f226"],
        ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    ),
    "embed_tokens.weight": (
        262144,
        ["d0f25bd646a345d3823c4b1b238c7103", "378bfb1c096146f58c5224584dffc505"],
        ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
    ),
}
HEAD = re.compile(
    r"(^|\.)(lm_head|output)\.weight$|embed_tokens\.weight$|^tok_embeddings"
)


def student_pairs() -> None:
    rng = np.random.default_rng(1)
    for name, (vocab, studs, base) in PAIRS.items():
        starts = np.sort(rng.choice(vocab // 100, 5, replace=False)) * 100
        blocks = [(int(a), int(a) + 100) for a in starts]
        bk, bf = locate(*base, name)
        ref = st.read_rows(*base, bf, bk, blocks)
        xs = []
        for s in studs:
            m = STUDENT_MODELS[f"henryac/{s}"]
            k, f = locate(m.repo_id, m.revision, name)
            xs.append(st.read_rows(m.repo_id, m.revision, f, k, blocks))
        da, db = xs[0] - ref, xs[1] - ref
        cos = np.sum(da * db) / (np.linalg.norm(da) * np.linalg.norm(db))
        print(
            f"{name}: |a-base|/|base|={np.linalg.norm(da) / np.linalg.norm(ref):.2e} "
            f"|b-base|/|base|={np.linalg.norm(db) / np.linalg.norm(ref):.2e} "
            f"|a-b|/|base|={np.linalg.norm(xs[0] - xs[1]) / np.linalg.norm(ref):.2e} "
            f"cos(delta_a, delta_b)={cos:.3f}"
        )


def teacher_heads() -> None:
    for key, (repo, rev) in TEACHERS.items():
        idx = st.index(repo, rev)
        heads = sorted(k for k in idx if HEAD.search(k) and "layers" not in k)
        for k in heads:
            t = st.meta(repo, rev, idx[k], k)
            print(f"{key:9s} {k:45s} {t['dtype']:8s} {t['shape']}")


def gemma_tokenizers() -> None:
    a = st.read(*PAIRS["embed_tokens.weight"][2], "tokenizer.json")
    b = st.read(
        "google/gemma-4-31B-it",
        "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "tokenizer.json",
    )
    same = hashlib.sha256(a).digest() == hashlib.sha256(b).digest()
    print("gemma 12B-it vs 31B-it tokenizer.json identical:", same)


if __name__ == "__main__":
    gemma_tokenizers()
    teacher_heads()
    student_pairs()
    print("GB", round(st.total_gb(), 3))
