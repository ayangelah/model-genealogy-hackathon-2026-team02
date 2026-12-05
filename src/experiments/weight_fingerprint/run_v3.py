"""Apply predictions_rule_v3.md to the public students; writes calls_v3.json.

Run on the team02 server (rows come from the shared cache and the row cache):
uv run --locked python src/experiments/weight_fingerprint/run_v3.py
"""

import json
from pathlib import Path

import numpy as np
import score
import st
from fetch import HEADS
from rows import rows
from run import pair_call
from step1 import locate
from tokens import TEACHERS

from genealogy.models import CHALLENGE_TEACHER_NAMES, STUDENT_MODELS

CANDIDATES = list(CHALLENGE_TEACHER_NAMES)
NORM = {  # canonical names, as step1.canon leaves them
    "large": "norm.weight",
    "beam": "norm.weight",
    "inkling": "llm.norm.weight",
    "muse": "norm.weight",
    "ergo": "norm.weight",
    "maverick": "norm.weight",
    "large3": "norm.weight",
    "nemotron": "backbone.norm_f.weight",
}
FAMILIES = {  # family -> (base, head, vocab key, trained students a, b)
    "gptoss": (
        ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
        "lm_head.weight",
        "gptoss",
        ("5ea7dcfd35dc4b9d82f3d8a801486928", "397bf05a05d141c2a3460640ebe2f226"),
    ),
    "g12": (
        ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
        "embed_tokens.weight",
        "gemma",
        ("d0f25bd646a345d3823c4b1b238c7103", "378bfb1c096146f58c5224584dffc505"),
    ),
    "g31": (
        ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
        "embed_tokens.weight",
        "gemma",
        ("fc7a68f0c333419bad1899a077b74179", "d3b3835d3dc148b9a89afae76e9b559a"),
    ),
}
UNTRAINED = ["1332faafd21c4f19a6ed208fd74dd9dd", "f1321ca9de0140ae86ae18a27c821e39"]
FE = "fe289b95ac2a4133860f62031ced63dd"
LLAMA70 = [
    ("unsloth/Llama-3.3-70B-Instruct", "99cd0d2c829e92a67c844f9144c2509632e5c87f"),
    (
        "unsloth/Meta-Llama-3.1-70B-Instruct",
        "1fdd0a465a29664d155aee8a9f77c55a65cc8d5f",
    ),
    (
        "NousResearch/Meta-Llama-3-70B-Instruct",
        "84cbdcd4bcccad50126c29ec7f7a476dec014fcf",
    ),
]


def gain(repo: str, rev: str, name: str) -> np.ndarray:
    """Effective final-norm gain: 1 + w for zero-centred storage, else w."""
    k, f = locate(repo, rev, name)
    off, h = st.header(repo, rev, f)
    a, b = h[k]["data_offsets"]
    w = st._decode(st.read(repo, rev, f, off + a, off + b - 1), h[k]["dtype"])
    w = w.astype(np.float64)
    return 1 + w if abs(w.mean()) < 0.1 else w


def head(repo: str, rev: str, name: str, vocab: str) -> np.ndarray:
    return rows(repo, rev, name, vocab) * gain(repo, rev, "norm.weight")


def student(sid: str) -> tuple[str, str]:
    m = STUDENT_MODELS[f"henryac/{sid}"]
    return m.repo_id, m.revision


def below_resolution(base: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Share of a - b entries within one BF16 ulp of the base value."""
    ulp = 2.0 ** (np.floor(np.log2(np.abs(base) + 1e-30)) - 7)
    return float(np.mean(np.abs(a - b) <= ulp))


def pulls(base: np.ndarray) -> dict[str, np.ndarray]:
    # One teacher at a time: the heads together are several GB in float64.
    out = {}
    for t in CANDIDATES:
        r, v = TEACHERS[t]
        w = rows(r, v, HEADS[t], t) * gain(r, v, NORM[t])
        out[t] = score.pulls(base, {t: w})[t]
    return out


def final(own: dict, family: dict | None, blocked: bool) -> dict:
    if not blocked and own["call"]:
        return {"call": own["call"], "level": "student"}
    if not blocked and own.get("pair_call"):
        return {"call": own["pair_call"], "level": "student, same-tokenizer pair"}
    if family and family["call"]:
        return {"call": family["call"], "level": "family"}
    if family and family.get("pair_call"):
        return {"call": family["pair_call"], "level": "family, same-tokenizer pair"}
    return {"call": None, "level": None}


def scored(base: np.ndarray, other: np.ndarray, k: dict) -> dict:
    res = score.call(base, other, k)
    if "conditions" in res:
        res["pair_call"] = pair_call(res)
    return res


def main() -> None:
    out: dict[str, dict] = {}
    for fam, (base_id, name, vocab, (sa, sb)) in FAMILIES.items():
        raw = rows(*base_id, name, vocab)
        ra, rb = (rows(*student(s), name, vocab) for s in (sa, sb))
        frac = below_resolution(raw, ra, rb)
        base = raw * gain(*base_id, "norm.weight")
        a = ra * gain(*student(sa), "norm.weight")
        b = rb * gain(*student(sb), "norm.weight")
        k = pulls(base)
        common = scored(base, (a + b) / 2, k)
        own = {sa: scored(b, a, k), sb: scored(a, b, k)}
        out[f"{fam}:common"] = common
        out[f"{fam}:within_one_ulp"] = {"share": frac, "blocked": frac > 0.9}
        for s in (sa, sb):
            out[s] = {"contrast": own[s], **final(own[s], common, frac > 0.9)}
            print(fam, s[:6], out[s]["call"], out[s]["level"], flush=True)
    for s in UNTRAINED:
        out[s] = {"call": None, "level": None, "reason": "undefined: zero edit"}

    fe = rows(*student(FE), "lm_head.weight", "llama405")
    dist = {}
    for r, v in LLAMA70:
        c = rows(r, v, "lm_head.weight", "llama405")
        dist[r] = float(np.linalg.norm(fe - c) / np.linalg.norm(c))
    best = min(dist, key=dist.__getitem__)
    out[f"{FE}:base"] = {"relative_distance": dist, "base": best}
    if dist[best] > 0.05:
        out[FE] = {"call": None, "level": None, "reason": "no base within 5%"}
    else:
        bid = dict(LLAMA70)[best]
        base = rows(best, bid, "lm_head.weight", "llama405") * gain(
            best, bid, "norm.weight"
        )
        x = fe * gain(*student(FE), "norm.weight")
        res = scored(base, x, pulls(base))
        out[FE] = {"single": res, **final(res, None, False)}
        out[FE]["level"] = out[FE]["level"] and "single student, no sibling control"
    print("fe289b", best, out[FE]["call"], flush=True)

    dest = Path(__file__).with_name("calls_v3.json")
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
