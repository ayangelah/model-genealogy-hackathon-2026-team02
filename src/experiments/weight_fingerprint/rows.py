"""Unembedding rows on the shared tokens (36,760 x d).

Cached as exact BF16 bits (uint16) under outputs/weight_fingerprint/rows/.
"""

import json

import numpy as np
import st
from step1 import locate

ROWS = st.OUT / "rows"
ROWS.mkdir(exist_ok=True)


def shared_ids(vocab_key: str) -> list[int]:
    return json.loads((st.OUT / "shared_tokens.json").read_text())[vocab_key]


def rows(repo: str, rev: str, name: str, vocab_key: str) -> np.ndarray:
    """float32 rows of the tensor whose canonical name is `name`."""
    p = ROWS / f"{repo.replace('/', '__')}@{rev}__{name}.npy"
    if p.exists():
        return (np.load(p).astype(np.uint32) << 16).view(np.float32)
    k, f = locate(repo, rev, name)
    x = st.select_rows(repo, rev, f, k, shared_ids(vocab_key))
    # Sources are BF16, so the top 16 bits of each float32 are exact.
    np.save(p, (x.view(np.uint32) >> 16).astype(np.uint16))
    return x
