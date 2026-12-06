"""Read the distillation corpus out of a student's token rows.

Fine-tuning on text moves a token's embedding/unembedding row roughly in proportion
to how often the token occurs in the training text. So per-token edit size
e(t) = |W_student[t] - W_base[t]| is a fingerprint of the corpus. Each teacher's
distinctive tokens (log-odds against the other teachers, in the student tokenizer)
are read off e(t); teachers that were used should score higher.

Teacher text: the tier01 corpus (200 prompts per teacher, final answers in "text").
Answer keys (all public, opened at the user's request) are used only to evaluate.
Run on the team02 server: uv run --locked python .../corpus_fp.py
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import st
from step1 import locate
from tokenizers import Tokenizer

from genealogy.models import CHALLENGE_TEACHER_NAMES, STUDENT_MODELS

TEACHERS = list(CHALLENGE_TEACHER_NAMES)
CORPUS = Path("/home/team02/ethan-weight-fingerprint/outputs/tier01/corpus")
KEYS = st.OUT / "keys"
TOP = 200  # distinctive tokens per teacher
GPTOSS = ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee")
G12 = ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d")
G31 = ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475")
L70 = (
    "unsloth/Meta-Llama-3.1-70B-Instruct",
    "1fdd0a465a29664d155aee8a9f77c55a65cc8d5f",
)
STUDENTS = {  # student -> (base, head tensor)
    "5ea7dcfd35dc4b9d82f3d8a801486928": (GPTOSS, "lm_head.weight"),
    "397bf05a05d141c2a3460640ebe2f226": (GPTOSS, "lm_head.weight"),
    "d0f25bd646a345d3823c4b1b238c7103": (G12, "embed_tokens.weight"),
    "378bfb1c096146f58c5224584dffc505": (G12, "embed_tokens.weight"),
    "fc7a68f0c333419bad1899a077b74179": (G31, "embed_tokens.weight"),
    "d3b3835d3dc148b9a89afae76e9b559a": (G31, "embed_tokens.weight"),
    "fe289b95ac2a4133860f62031ced63dd": (L70, "lm_head.weight"),
}


def texts(teacher: str, field: str) -> list[str]:
    out = []
    for part in ("pilot", "agentic"):
        for line in open(CORPUS / part / f"teacher_{teacher}.jsonl"):
            r = json.loads(line)
            if r.get(field):
                out.append(r[field])
    return out


def counts(tok: Tokenizer, field: str) -> dict[str, Counter]:
    return {
        t: Counter(i for e in tok.encode_batch(texts(t, field)) for i in e.ids)
        for t in TEACHERS
    }


def distinctive(c: dict[str, Counter]) -> dict[str, np.ndarray]:
    """Top tokens per teacher by log-odds with a Dirichlet prior (Monroe et al.)."""
    pool = sum(c.values(), Counter())
    ids = np.array(sorted(pool))
    a = np.array([pool[i] for i in ids], float) + 1.0
    a0 = a.sum()
    out = {}
    for t in TEACHERS:
        y = np.array([c[t][i] for i in ids], float)
        z = np.array([pool[i] - c[t][i] for i in ids], float)
        n, m = y.sum(), z.sum()
        d = np.log((y + a) / (n + a0 - y - a)) - np.log((z + a) / (m + a0 - z - a))
        z_score = d / np.sqrt(1 / (y + a) + 1 / (z + a))
        keep = y >= 3
        out[t] = ids[keep][np.argsort(-z_score[keep])[:TOP]]
    return out


def row_edit(base: tuple[str, str], sid: str, name: str) -> tuple[np.ndarray, ...]:
    """Per-row |W_s - W_b| and |W_b| over the whole vocabulary, in 64 MB pieces."""
    m = STUDENT_MODELS[f"henryac/{sid}"]
    (kb, fb), (ks, fs) = locate(*base, name), locate(m.repo_id, m.revision, name)
    ob, hb = st.header(*base, fb)
    os_, hs = st.header(m.repo_id, m.revision, fs)
    n, d = hb[kb]["shape"]
    dtb, dts = hb[kb]["dtype"], hs[ks]["dtype"]
    rb, rs = d * st.ITEM[dtb], d * st.ITEM[dts]
    step = max(1, (64 << 20) // max(rb, rs))
    dn, bn = np.empty(n), np.empty(n)
    b0, s0 = ob + hb[kb]["data_offsets"][0], os_ + hs[ks]["data_offsets"][0]
    for a in range(0, n, step):
        z = min(n, a + step)
        wb = st._decode(st.read(*base, fb, b0 + a * rb, b0 + z * rb - 1), dtb)
        ws = st._decode(
            st.read(m.repo_id, m.revision, fs, s0 + a * rs, s0 + z * rs - 1), dts
        )
        wb, ws = wb.reshape(-1, d).astype(np.float64), ws.reshape(-1, d)
        dn[a:z] = np.linalg.norm(ws - wb, axis=1)
        bn[a:z] = np.linalg.norm(wb, axis=1)
    return dn, bn


def used(sid: str) -> set[str]:
    k = json.loads((KEYS / f"{sid[:6]}.json").read_text())["ground_truth"]
    return {t for cap in k.values() for t, v in cap.items() if v}


def auc(pos: list[float], neg: list[float]) -> float:
    # a teacher with no edited distinctive rows scores NaN, which compares False
    pos, neg = [p for p in pos if not np.isnan(p)], [q for q in neg if not np.isnan(q)]
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def main() -> None:
    tokcache: dict = {}
    pos, neg = {"text": [], "reasoning": []}, {"text": [], "reasoning": []}
    for sid, (base, name) in STUDENTS.items():
        if base not in tokcache:
            p = st.read(*base, "tokenizer.json")
            tok = Tokenizer.from_str(p.decode())
            tokcache[base] = {f: distinctive(counts(tok, f)) for f in pos}
        dn, bn = row_edit(base, sid, name)
        # Residual of log edit after the part explained by the row's base norm.
        x, y = np.log(bn + 1e-12), np.log(dn + 1e-12)
        ok = dn > 0
        coef = np.polyfit(x[ok], y[ok], 1)
        res = np.where(ok, y - np.polyval(coef, x), np.nan)
        res = (res - np.nanmean(res)) / np.nanstd(res)
        u = used(sid)
        for f in pos:
            sc = {t: float(np.nanmean(res[tokcache[base][f][t]])) for t in TEACHERS}
            order = sorted(sc, key=lambda t: -sc[t])
            pos[f] += [sc[t] for t in u]
            neg[f] += [sc[t] for t in TEACHERS if t not in u]
            ranks = {t: order.index(t) + 1 for t in u}
            print(
                f"{sid[:6]} {f:9s} edited rows {ok.mean():.2f} used ranks {ranks} | "
                + " ".join(f"{t}:{sc[t]:+.2f}" for t in order),
                flush=True,
            )
    for f in pos:
        print(f"AUC used vs unused ({f}): {auc(pos[f], neg[f]):.3f}", flush=True)


if __name__ == "__main__":
    main()
