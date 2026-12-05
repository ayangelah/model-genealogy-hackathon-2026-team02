"""Readable artifacts for the weight-space-programming reading test (wsp_test.md).

For each trained public student, the top singular directions of its edit in the
last three MLP down_proj layers (attention o_proj for gpt-oss, whose MLPs are
experts), each pushed through the student's own final norm and unembedding: the
tokens each direction promotes and suppresses. Plus a base-weight sanity artifact
per family and two controls (an untrained copy, a random direction). Students are
written under shuffled letters; the letter -> student map goes to a separate file.
Run on the team02 server: uv run --locked python .../wsp_read.py
"""

import json
import random
import re

import numpy as np
import st
from private_scan import FAMILIES, find, full
from step1 import canon
from tokenizers import Tokenizer

from genealogy.models import STUDENT_MODELS

STUDENTS = {  # trained public students and the untrained-copy control
    "5ea7dcfd35dc4b9d82f3d8a801486928": "gptoss",
    "397bf05a05d141c2a3460640ebe2f226": "gptoss",
    "d0f25bd646a345d3823c4b1b238c7103": "g12",
    "378bfb1c096146f58c5224584dffc505": "g12",
    "fc7a68f0c333419bad1899a077b74179": "g31",
    "d3b3835d3dc148b9a89afae76e9b559a": "g31",
    "fe289b95ac2a4133860f62031ced63dd": "l70",
    "1332faafd21c4f19a6ed208fd74dd9dd": "g12",
}
DIRS, TOPN = 4, 25
OUT = st.OUT / "wsp"


def model_tensors(repo: str, rev: str) -> dict[str, tuple[str, str]]:
    """canonical name -> (key, file) for every tensor in the repo."""
    return {canon(k): (k, f) for k, f in st.index(repo, rev).items()}


def readout(tok: Tokenizer, unemb: np.ndarray, gain: np.ndarray, u: np.ndarray):
    logits = unemb @ (gain * u)
    order = np.argsort(logits)
    show = lambda ids: [tok.decode([int(i)]) for i in ids]  # noqa: E731
    return show(order[::-1][:TOPN]), show(order[:TOPN])


def directions(d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k left singular vectors (columns) and their share of ||d||^2."""
    w, v = np.linalg.eigh(d.astype(np.float64) @ d.T.astype(np.float64))
    idx = np.argsort(w)[::-1][:k]
    return v[:, idx], w[idx] / w.sum()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = random.Random(0)
    letters = list("ABCDEFGHIJ")
    rng.shuffle(letters)
    ids = list(STUDENTS) + ["random-direction"]
    label = dict(zip(ids, letters))
    (OUT / "labels.json").write_text(json.dumps(label, indent=1))
    sane_done: set[str] = set()
    for sid in ids:
        if (OUT / f"student_{label[sid]}.md").exists():
            continue
        fam = "g12" if sid == "random-direction" else STUDENTS[sid]
        brepo, brev, ref_id, _ = FAMILIES[fam]
        ref = next(m for k, m in STUDENT_MODELS.items() if ref_id in k)
        src = ref if sid == "random-direction" else STUDENT_MODELS[f"henryac/{sid}"]
        names = model_tensors(src.repo_id, src.revision)
        layers = sorted(
            {int(m.group(1)) for n in names if (m := re.search(r"layers\.(\d+)\.", n))}
        )
        part = "self_attn.o_proj" if fam == "gptoss" else "mlp.down_proj"
        head = "lm_head.weight" if "lm_head.weight" in names else "embed_tokens.weight"
        unemb = full(src.repo_id, src.revision, names[head][1], names[head][0])
        unemb = unemb.astype(np.float32)
        g = full(src.repo_id, src.revision, *reversed(names["norm.weight"]))
        gain = (1 + g) if abs(g.mean()) < 0.5 else g  # Gemma stores w with x*(1+w)
        has_tok = "tokenizer.json" in st.files(src.repo_id, src.revision)
        trepo, trev = (src.repo_id, src.revision) if has_tok else (brepo, brev)
        tok = Tokenizer.from_str(st.read(trepo, trev, "tokenizer.json").decode())
        lines = [f"# Student {label[sid]}", ""]
        bidx = st.index(brepo, brev)
        for layer in layers[-3:]:
            want = f"layers.{layer}.{part}.weight"
            bk, bf = find(brepo, brev, want, bidx)
            base = full(brepo, brev, bf, bk).astype(np.float32)
            if sid == "random-direction":
                d = np.random.default_rng(layer).standard_normal(base.shape) * 1e-3
            else:
                k, f = names[want]
                d = full(src.repo_id, src.revision, f, k).astype(np.float32) - base
            rel = float(np.linalg.norm(d) / np.linalg.norm(base))
            lines.append(f"## layer {layer} {part}: edit size {rel:.2e} of base")
            if rel == 0:
                lines += ["edit is exactly zero", ""]
                continue
            u, share = directions(d, DIRS)
            for i in range(DIRS):
                up, down = readout(tok, unemb, gain, u[:, i])
                lines += [
                    f"### direction {i + 1} ({share[i]:.1%} of edit energy)",
                    f"pole +: {up}",
                    f"pole -: {down}",
                ]
            lines.append("")
            if fam not in sane_done and layer == layers[-1]:
                ub, _ = directions(base, 2)
                sane = [f"# Sanity: base {fam} layer {layer} weight directions"]
                for i in range(2):
                    up, down = readout(tok, unemb, gain, ub[:, i])
                    sane += [f"pole +: {up}", f"pole -: {down}"]
                (OUT / f"sanity_{fam}.md").write_text("\n".join(sane) + "\n")
                sane_done.add(fam)
        (OUT / f"student_{label[sid]}.md").write_text("\n".join(lines) + "\n")
        print("wrote", label[sid], flush=True)


if __name__ == "__main__":
    main()
