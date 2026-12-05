"""Step 1: how far did each student move from its base, and where?

Samples 20 contiguous 100-row blocks of the embedding (and untied lm_head) and
the first 256 rows of a few late-layer matrices. If embeddings are bit-identical
to the base, the embedding feature is dead for that family.
Run: uv run --locked python src/experiments/weight_fingerprint/step1.py
"""

import re

import numpy as np
import st

from genealogy.models import STUDENT_MODELS

BASES = {
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "google/gemma-4-12B-it": "43c9d014b231474fa7212dbb48a762566c2b255d",
    "google/gemma-4-31B-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
}
FAMILIES = {
    "gptoss": (
        ["5ea7dcfd35dc4b9d82f3d8a801486928", "397bf05a05d141c2a3460640ebe2f226"],
        "openai/gpt-oss-20b",
        201088,
        [
            "embed_tokens.weight",
            "lm_head.weight",
            "layers.22.self_attn.o_proj.weight",
            "layers.22.self_attn.q_proj.weight",
        ],
    ),
    "g12": (
        [
            "d0f25bd646a345d3823c4b1b238c7103",
            "378bfb1c096146f58c5224584dffc505",
            "1332faafd21c4f19a6ed208fd74dd9dd",
        ],
        "google/gemma-4-12B-it",
        262144,
        [
            "embed_tokens.weight",
            "layers.46.self_attn.o_proj.weight",
            "layers.46.mlp.down_proj.weight",
        ],
    ),
    "g31": (
        [
            "fc7a68f0c333419bad1899a077b74179",
            "d3b3835d3dc148b9a89afae76e9b559a",
            "f1321ca9de0140ae86ae18a27c821e39",
        ],
        "google/gemma-4-31B-it",
        262144,
        [
            "embed_tokens.weight",
            "layers.58.self_attn.o_proj.weight",
            "layers.58.mlp.down_proj.weight",
        ],
    ),
}


def canon(name: str) -> str:
    """Strip the model./language_model. prefixes that differ between repos."""
    return re.sub(r"^(model\.)?(language_model\.)?(model\.)?", "", name)


def locate(repo: str, rev: str, name: str) -> tuple[str, str]:
    hits = [(k, f) for k, f in st.index(repo, rev).items() if canon(k) == name]
    if len(hits) != 1:
        raise KeyError(f"{repo}: {len(hits)} tensors match {name}")
    return hits[0]


def main() -> None:
    rng = np.random.default_rng(0)
    for fam, (students, base, vocab, names) in FAMILIES.items():
        brev = BASES[base]
        for name in names:
            if "embed" in name or "lm_head" in name:
                starts = np.sort(rng.choice(vocab // 100, 20, replace=False)) * 100
                blocks = [(int(a), int(a) + 100) for a in starts]
            else:
                blocks = [(0, 256)]
            bk, bf = locate(base, brev, name)
            ref = st.read_rows(base, brev, bf, bk, blocks)
            bdt = st.meta(base, brev, bf, bk)["dtype"]
            for s in students:
                m = STUDENT_MODELS[f"henryac/{s}"]
                k, f = locate(m.repo_id, m.revision, name)
                x = st.read_rows(m.repo_id, m.revision, f, k, blocks)
                dt = st.meta(m.repo_id, m.revision, f, k)["dtype"]
                d = x - ref
                rows = np.linalg.norm(d, axis=1) / np.linalg.norm(ref, axis=1)
                rel = np.linalg.norm(d) / np.linalg.norm(ref)
                print(
                    f"{fam} {s[:6]} {name:36s} {dt}/{bdt} "
                    f"changed={np.mean(d != 0):.3f} rel={rel:.2e} "
                    f"rowsChanged={np.mean(rows > 0):.3f}",
                    flush=True,
                )
    print("GB", round(st.total_gb(), 3))


if __name__ == "__main__":
    main()
