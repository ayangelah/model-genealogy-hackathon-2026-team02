"""Pre-rule measurements on the Gemma-12B family (students and control only, no
teacher): |D|/|B|, the second-order share ||D Dᵀ|| / ||dG||, cos(dG, G_base),
and how much of D's energy sits in its top singular directions.
Run: uv run --locked python src/experiments/weight_fingerprint/geom_check.py
"""

import geom
import numpy as np
from rows import rows

from genealogy.models import STUDENT_MODELS

BASE = ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d")
CONTROL = ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
STUDENTS = ["d0f25bd646a345d3823c4b1b238c7103", "378bfb1c096146f58c5224584dffc505"]
NAME = "embed_tokens.weight"


def main() -> None:
    b = rows(*BASE, NAME, "gemma")
    # The control edit is pretrained -> it, so its "base" is the pretrained model.
    edits = {"control(pt->it)": (rows(*CONTROL, NAME, "gemma"), b)}
    for s in STUDENTS:
        m = STUDENT_MODELS[f"henryac/{s}"]
        edits[s[:6]] = (b, rows(m.repo_id, m.revision, NAME, "gemma"))
    for k, (x, y) in edits.items():
        z = geom.prep(x, y, False)
        d = z.shape[1] // 2
        base, delta = z[:, :d], z[:, d:]
        ndg = np.sqrt(geom.inner(z, z))
        p = z.T @ base
        cos_gb = np.trace(geom._m(d) @ p @ p.T) / (ndg * np.linalg.norm(base.T @ base))
        sv = np.linalg.svd(delta, compute_uv=False) ** 2
        sh = np.cumsum(sv) / sv.sum()
        print(
            f"{k:16s} |D|/|B| {np.linalg.norm(delta) / np.linalg.norm(base):.2e}  "
            f"second-order share {np.linalg.norm(delta.T @ delta) / ndg:.3f}  "
            f"cos(dG,G_base) {cos_gb:+.3f}  "
            f"D energy in top1/8/64 sv {sh[0]:.3f}/{sh[7]:.3f}/{sh[63]:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
