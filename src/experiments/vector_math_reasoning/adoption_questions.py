"""Answer-adoption test, step 1: sample MMLU-Pro questions. CPU only.

  adoption_questions.py fetch    one dataset_info request and one download of the test
                                 parquet into the shared cache (run with the repo env
                                 inside tmux session angela)
  adoption_questions.py sample   read the parquet (needs pyarrow: analysis env) and write
                                 questions.jsonl

Sampling, fixed before any model was asked: only questions with exactly ten options;
random.Random(0); 300 from category "math" (capability "math"), then 300 from all
categories other than "math" and "computer science" (capability "reasoning"), each
drawn without replacement from the candidates sorted by question_id.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO = "TIGER-Lab/MMLU-Pro"
OUT = Path("/home/team02/model-genealogy/vector_math/results/reasoning/adoption")
LETTERS = "ABCDEFGHIJ"
SEED, N_PER_CAP = 0, 300
INSTRUCTION = "Answer with the letter of the correct option only (A to J). Do not explain."


def build_prompt(question, options):
    lines = [question.strip(), ""] + [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    return "\n".join(lines + ["", INSTRUCTION])


def fetch():
    from huggingface_hub import HfApi, constants, hf_hub_download

    info = HfApi().dataset_info(REPO, files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings}
    test = [f for f in files if f.endswith(".parquet") and "test" in f]
    print("cache", constants.HF_HUB_CACHE, "sha", info.sha, "gated", info.gated, "files", files)
    if len(test) != 1:
        raise SystemExit(f"expected one test parquet, found {test}")
    path = hf_hub_download(REPO, test[0], repo_type="dataset", revision=info.sha)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source.json").write_text(json.dumps(dict(repo=REPO, revision=info.sha, file=test[0], path=path, bytes=files[test[0]]), indent=1))
    print("downloaded", path)


def sample():
    import pyarrow.parquet as pq

    src = json.loads((OUT / "source.json").read_text())
    rows = pq.read_table(src["path"]).to_pylist()
    print("rows", len(rows), "columns", sorted(rows[0]))
    print("categories", dict(Counter(r["category"] for r in rows)))
    print("option counts", dict(sorted(Counter(len(r["options"]) for r in rows).items())))
    ten = sorted((r for r in rows if len(r["options"]) == 10), key=lambda r: r["question_id"])
    pools = dict(math=[r for r in ten if r["category"] == "math"],
                 reasoning=[r for r in ten if r["category"] not in ("math", "computer science")])
    rng = random.Random(SEED)
    out = []
    for cap in ("math", "reasoning"):
        picked = rng.sample(pools[cap], N_PER_CAP)
        for r in picked:
            out.append(dict(qid=f"mmlupro-{r['question_id']}", capability=cap, question_id=r["question_id"],
                            category=r["category"], src=r.get("src"), answer=r["answer"],
                            options=[str(o) for o in r["options"]], prompt=build_prompt(r["question"], r["options"])))
        print(cap, "pool", len(pools[cap]), "sampled", len(picked), dict(Counter(r["category"] for r in picked)))
    assert len({q["qid"] for q in out}) == len(out)
    (OUT / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in out))
    meta = dict(source=src, seed=SEED, n_per_capability=N_PER_CAP, instruction=INSTRUCTION,
                rule="exactly ten options; math = category math; reasoning = all categories except math and computer science",
                pool_sizes={k: len(v) for k, v in pools.items()},
                sampled_categories={cap: dict(Counter(q["category"] for q in out if q["capability"] == cap)) for cap in pools},
                key_letter_counts=dict(sorted(Counter(q["answer"] for q in out).items())))
    (OUT / "questions_meta.json").write_text(json.dumps(meta, indent=1))
    print("example prompt:\n" + out[0]["prompt"])


if __name__ == "__main__":
    {"fetch": fetch, "sample": sample}[sys.argv[1]]()
