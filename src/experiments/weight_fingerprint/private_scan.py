"""Student-to-student weight comparison on one mid-depth tensor per base.

For every student (public and private) on a base: is the tensor byte-identical to
the base (untrained copy), how large is the edit, and how parallel is it to every
other student's edit on the same base (same training run -> cosine near 1).
Public answer keys label the public students; private students inherit nothing
here, the matrix is for reading.

One-tensor-per-file repos store tensors in module order, so the file holding a
tensor is looked up once per base in a reference repo and its header is checked
in each student. Output: private_scan.json and printed tables.
Run on the team02 server: uv run --locked python .../private_scan.py
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import st
from step1 import canon

from genealogy.models import PUBLIC_MODELS, STUDENT_MODELS

PUBLIC = {m.id.split("/")[1] for m in PUBLIC_MODELS}

FAMILIES = {  # family -> (base repo, base rev, reference student, tensor)
    "g12": (
        "google/gemma-4-12B-it",
        "43c9d014b231474fa7212dbb48a762566c2b255d",
        "fcc75b6a7add4ce382ed35ae1467726b",
        "layers.24.mlp.down_proj.weight",
    ),
    "g31": (
        "google/gemma-4-31B-it",
        "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "13b7febb4f864556abf06fe96be0337b",
        "layers.30.mlp.down_proj.weight",
    ),
    "gptoss": (
        "openai/gpt-oss-20b",
        "6cee5e81ee83917806bbde320786a8fb61efebee",
        "9e85d3",
        "layers.12.self_attn.o_proj.weight",
    ),
    "l70": (
        "unsloth/Meta-Llama-3.1-70B-Instruct",
        "1fdd0a465a29664d155aee8a9f77c55a65cc8d5f",
        "fe289b95ac2a4133860f62031ced63dd",
        "layers.40.mlp.down_proj.weight",
    ),
    "apertus": (  # the true base; de732c is a student measured against it
        "swiss-ai/Apertus-v1.5-8B",
        "1519de0ae7f3d114879291810a58259966f64c99",
        "9bce30de9e4545eb98eab066ff815a1e",
        "layers.16.mlp.down_proj.weight",
    ),
}
SHAPES = {  # token-row shape -> family, from each repo's headers
    (262144, 3840): "g12",
    (262144, 5376): "g31",
    (201088, 2880): "gptoss",
    (128256, 8192): "l70",
    (266752, 4096): "apertus",
}


def full(repo: str, rev: str, fn: str, name: str) -> np.ndarray:
    off, h = st.header(repo, rev, fn)
    a, b = h[name]["data_offsets"]
    x = st._decode(st.read(repo, rev, fn, off + a, off + b - 1), h[name]["dtype"])
    return x.reshape(h[name]["shape"])


def find(repo: str, rev: str, want: str, ref: dict[str, str]) -> tuple[str, str]:
    """(tensor key, file) for canonical name `want`, via the reference layout."""
    for k, f in ref.items():
        if canon(k) == want:
            try:
                h = st.header(repo, rev, f)[1]
            except Exception:
                break
            if k in h:
                return k, f
    hits = [(k, f) for k, f in st.index(repo, rev).items() if canon(k) == want]
    return hits[0]


def family_of(m) -> str:
    files = sorted(
        f for f in st.files(m.repo_id, m.revision) if f.endswith(".safetensors")
    )
    for f in files[:4]:
        for k, v in st.header(m.repo_id, m.revision, f)[1].items():
            if re.search(r"embed_tokens\.weight$", k) and k.count(".") <= 4:
                fam = SHAPES.get(tuple(v["shape"]))
                if fam:
                    return fam
    raise KeyError(m.id)


def main() -> None:
    by_fam: dict[str, list[str]] = {f: [] for f in FAMILIES}
    with ThreadPoolExecutor(8) as ex:
        ms = list(STUDENT_MODELS.values())
        for m, fam in zip(ms, ex.map(family_of, ms)):
            by_fam[fam].append(m.id.split("/")[1])
    out = {}
    for fam, (brepo, brev, ref_id, want) in FAMILIES.items():
        ref_id = next(s for s in by_fam[fam] if s.startswith(ref_id))
        rm = STUDENT_MODELS[f"henryac/{ref_id}"]
        ref = st.index(rm.repo_id, rm.revision)
        bk, bf = find(brepo, brev, want, st.index(brepo, brev))
        base = full(brepo, brev, bf, bk).astype(np.float64)
        sids = by_fam[fam]

        def edit(s: str) -> tuple[str, np.ndarray]:
            m = STUDENT_MODELS[f"henryac/{s}"]
            k, f = find(m.repo_id, m.revision, want, ref)
            return s, full(m.repo_id, m.revision, f, k) - base

        with ThreadPoolExecutor(4) as ex:
            d = dict(ex.map(edit, sids))
        # float64 throughout: float32 sums over ~1e8 entries drift (self-cos 1.0018)
        norm = {s: float(np.linalg.norm(x)) for s, x in d.items()}
        nb = float(np.linalg.norm(base))
        rel = {s: norm[s] / nb for s in d}
        live = [s for s in d if rel[s] > 0]
        cos = {
            a: {b: float(np.vdot(d[a], d[b])) / (norm[a] * norm[b]) for b in live}
            for a in live
        }
        public = sorted(s for s in d if s in PUBLIC)
        out[fam] = {
            "base": f"{brepo}@{brev}",
            "tensor": want,
            "rel_edit": rel,
            "cos": cos,
            "public": public,
        }
        print(f"== {fam} ({want}) vs {brepo}, {len(d)} students", flush=True)
        for s in sorted(d, key=lambda s: -rel[s]):
            near = sorted(
                ((cos[s][o], o) for o in live if o != s and s in cos), reverse=True
            )[:3]
            tag = "PUBLIC" if s in public else "      "
            print(
                f"  {s[:6]} {tag} rel {rel[s]:.2e} "
                + ("UNTRAINED" if rel[s] == 0 else "")
                + " ".join(f"{o[:6]}:{c:+.3f}" for c, o in near),
                flush=True,
            )
    Path(__file__).with_name("private_scan.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
