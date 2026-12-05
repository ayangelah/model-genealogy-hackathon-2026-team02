"""Apply predictions_rule.md (v2) to the public students; writes calls.json.

Needs the rows cached by fetch.py and geom_check.py.
Run: uv run --locked python src/experiments/weight_fingerprint/run.py
"""

import json
from pathlib import Path

import numpy as np
import score
from fetch import HEADS
from rows import rows
from tokens import TEACHERS

from genealogy.models import STUDENT_MODELS

GEMMA = "embed_tokens.weight"
FAMILIES = {  # family -> (base, control or None, tensor, vocab key, students)
    "gptoss": (
        ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
        None,
        "lm_head.weight",
        "gptoss",
        ["5ea7dcfd35dc4b9d82f3d8a801486928", "397bf05a05d141c2a3460640ebe2f226"],
    ),
    "g12": (
        ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
        ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a"),
        GEMMA,
        "gemma",
        [
            "d0f25bd646a345d3823c4b1b238c7103",
            "378bfb1c096146f58c5224584dffc505",
            "1332faafd21c4f19a6ed208fd74dd9dd",
        ],
    ),
    "g31": (
        ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
        ("google/gemma-4-31B", "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"),
        GEMMA,
        "gemma",
        [
            "fc7a68f0c333419bad1899a077b74179",
            "d3b3835d3dc148b9a89afae76e9b559a",
            "f1321ca9de0140ae86ae18a27c821e39",
        ],
    ),
}
UNTRAINED = {"1332faafd21c4f19a6ed208fd74dd9dd", "f1321ca9de0140ae86ae18a27c821e39"}
PAIRS = [{"muse", "maverick"}, {"large3", "nemotron"}]


def student_rows(sid: str, name: str, key: str) -> np.ndarray:
    m = STUDENT_MODELS[f"henryac/{sid}"]
    return rows(m.repo_id, m.revision, name, key)


def pair_call(res: dict) -> list[str] | None:
    """Same-tokenizer exception: top two are a pair and only they compete."""
    top, runner = res["top"], res["runner_up"]
    if res["call"] or runner is None or {top, runner} not in PAIRS:
        return None
    joint = res["boot_top_frac"] + (res["runner_up_frac"] or 0)
    if res["conditions"]["positive"] and res["conditions"]["perm"] and joint >= 0.99:
        return sorted([top, runner])
    return None


def main() -> None:
    out: dict[str, dict] = {}
    control_tops = []
    for fam, (base_id, ctrl_id, name, key, students) in FAMILIES.items():
        base = rows(*base_id, name, key)
        # One teacher at a time: all nine heads together are ~10 GB in float32.
        k = {
            t: score.pulls(base, {t: rows(*TEACHERS[t], HEADS[t], t)})[t]
            for t in TEACHERS
        }
        ctrl = None
        if ctrl_id:
            # Control edit is pretrained -> it, scored against the it-base pulls.
            ctrl = score.call(rows(*ctrl_id, name, key), base, k)
            control_tops.append(ctrl["top"])
            out[f"control:{fam}"] = ctrl
        edits = {s: student_rows(s, name, key) for s in students}
        for s, x in edits.items():
            res = score.call(base, x, k)
            if s in UNTRAINED:
                assert res["reason"].startswith("undefined"), s
            else:
                if res["call"] and ctrl:
                    beat = res["scores"][res["call"]] > ctrl["scores"][res["call"]]
                    res["conditions"]["beats_control"] = beat
                    if not beat:
                        res["call"], res["reason"] = None, "too weak to call"
                res["pair_call"] = pair_call(res)
            out[s] = res
            print(s[:6], fam, res.get("call"), res.get("pair_call"), res["reason"])
        if fam == "gptoss":
            a, b = (edits[s] for s in students)
            common = (a + b) / 2
            out["gptoss:common"] = score.call(base, common, k)
            out["gptoss:a-residual"] = score.call(common, a, k)
    for s in FAMILIES["gptoss"][4]:
        c = out[s]["call"]
        if c and control_tops and all(t == c for t in control_tops):
            out[s]["call"] = None
            out[s]["reason"] = "confounded with generic instruction tuning"
    dest = Path(__file__).with_name("calls.json")
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
