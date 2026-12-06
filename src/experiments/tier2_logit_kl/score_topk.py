"""Teacher-forced top-k next-token distributions of several models (queue task).

Config JSON: {"models": [{"label", "repo", "revision"}], "tokenizer_repo",
"tokenizer_revision", "teacher_dir", "max_answer_tokens" (default 512), "topk"
(default 50), "limit" (smoke: first N texts), "capabilities" (only these probes)}.
Models and tokenizer load read-only by absolute snapshot path
(genealogy.model_cache.find_cached_snapshot: organizer cache, then the team cache).
Texts: every non-empty teacher answer in teacher_dir/teacher_<t>.jsonl (logprob run),
plus the frozen tier01 corpus answers for teachers that have no file there. Each is
rendered as (user prompt -> assistant answer) with the shared tokenizer, as in
tier01_dataset_inference/score.py; only answer tokens are scored, one text per
forward. Writes per model <label>.npz (ids, lp: [N, k] top-k token ids and log-probs;
logp: [N] log-prob of the actual token) and <label>.index.json (per text: teacher,
pid, source, start row, n, char offsets of answer tokens, the answer text).
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = "/home/team02/hf-cache"
for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
    os.environ.pop(key, None)
ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
c = json.loads(Path(ap.parse_args().config).read_text())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from corpus import TEACHERS, prompts, teacher_texts  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from genealogy.model_cache import find_cached_snapshot  # noqa: E402


def snapshot(repo, revision):
    path = find_cached_snapshot(repo, revision)
    if path is None:
        raise SystemExit(f"{repo}@{revision}: no complete cached snapshot")
    return path


max_ans = c.get("max_answer_tokens", 512)
k = c.get("topk", 50)
out = Path(os.environ["TASK_OUTPUT_DIR"])
tok = AutoTokenizer.from_pretrained(
    snapshot(c["tokenizer_repo"], c["tokenizer_revision"])
)
probes = prompts()

texts = []
tdir = Path(c["teacher_dir"])
frozen = None
for t in TEACHERS:
    p = tdir / f"teacher_{t}.jsonl"
    if p.exists():
        recs = [json.loads(x) for x in p.read_text().splitlines()]
        texts += [("logprobs", t, r["pid"], r["text"]) for r in recs]
    else:
        frozen = frozen or teacher_texts()
        texts += [("frozen", t, pid, r["text"]) for pid, r in frozen[t].items()]
caps = c.get("capabilities")
texts = [
    x
    for x in texts
    if x[3].strip()
    and x[2] in probes
    and (not caps or probes[x[2]]["capability"] in caps)
]


def encode(prompt, answer):
    full = tok.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        tokenize=False,
    )
    full = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-05", full)
    body = answer if answer in full else answer.strip()
    x = tok.encode(full[: full.rindex(body)], add_special_tokens=False)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    return x, enc["input_ids"][:max_ans], enc["offset_mapping"][:max_ans], body


items = []
for src, t, pid, ans in texts:
    x, y, off, body = encode(probes[pid]["prompt"], ans)
    items.append(dict(source=src, teacher=t, pid=pid, x=x, y=y, off=off, body=body))
if c.get("limit"):
    items = items[: c["limit"]]
print(
    f"{len(items)} texts, {sum(len(i['y']) for i in items)} answer tokens", flush=True
)

for m in c["models"]:
    if (out / f"{m['label']}.npz").exists():
        continue
    t0 = time.time()
    path = snapshot(m["repo"], m["revision"])
    cfg = AutoConfig.from_pretrained(path)
    arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch, None) or AutoModelForCausalLM
    extra = {}
    qc = getattr(cfg, "quantization_config", None)
    qm = (
        (qc.get("quant_method") if isinstance(qc, dict) else qc.quant_method)
        if qc
        else None
    )
    if qm and "mxfp4" in str(qm).lower():
        extra["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
    model = cls.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        use_kernels=False,
        **extra,
    ).eval()
    print(f"{m['label']}: loaded {arch} in {time.time() - t0:.0f}s", flush=True)
    ids_all, lp_all, logp_all, index, row = [], [], [], [], 0
    for j, it in enumerate(items):
        a, n = len(it["x"]), len(it["y"])
        ids = torch.tensor([it["x"] + it["y"]], device="cuda")
        with torch.inference_mode():
            logits = model(input_ids=ids, use_cache=False).logits
            lp = torch.log_softmax(logits[0, a - 1 : a + n - 1].float(), -1)
            top = lp.topk(k, -1)
            logp = lp.gather(1, ids[0, a:, None])[:, 0]
        ids_all.append(top.indices.int().cpu().numpy())
        lp_all.append(top.values.half().cpu().numpy())
        logp_all.append(logp.cpu().numpy())
        index.append(
            dict(
                source=it["source"],
                teacher=it["teacher"],
                pid=it["pid"],
                start=row,
                n=n,
                off=it["off"],
                body=it["body"],
            )
        )
        row += n
        if j % 200 == 199:
            print(f"  {j + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    np.savez(
        out / f"{m['label']}.npz",
        ids=np.concatenate(ids_all),
        lp=np.concatenate(lp_all),
        logp=np.concatenate(logp_all),
    )
    (out / f"{m['label']}.index.json").write_text(
        json.dumps(dict(m, architecture=arch, items=index))
    )
    print(f"{m['label']}: done in {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
print("DONE", flush=True)
