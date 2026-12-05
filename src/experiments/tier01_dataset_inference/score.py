"""Teacher-forced per-token statistics of one model on all teacher answers (queue task).

Config JSON: {"repo", "revision", "label", "tokenizer_repo", "tokenizer_revision",
"max_answer_tokens" (default 1024), "limit" (smoke: only the N longest texts)}.
Each text is (chat-templated user prompt -> teacher answer), rendered as the
assistant turn of the base model's template; only answer tokens are scored. The
base tokenizer is used for students too, so student and base see identical ids.
Writes <label>.jsonl to $TASK_OUTPUT_DIR: teacher, pid, n_prefix, n_answer and
per answer token: logp (log-prob of the actual token), mu and sigma (mean and std
of log p over the predicted distribution, for Min-K%++).
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
    os.environ.pop(key, None)  # login shells point these elsewhere; use HF_HOME
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tier01"))
import torch  # noqa: E402
import transformers  # noqa: E402
from corpus import prompts, teacher_texts  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
c = json.loads(Path(ap.parse_args().config).read_text())
max_ans = c.get("max_answer_tokens", 1024)
out = Path(os.environ["TASK_OUTPUT_DIR"])
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(
    c["tokenizer_repo"], revision=c["tokenizer_revision"]
)
probes = prompts()


def encode(prompt, answer):
    full = tok.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        tokenize=False,
    )
    # gpt-oss stamps today's date into its system prompt; pin it so runs on
    # different days score the same tokens.
    full = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-05", full)
    # Templates may strip the content; score the answer as the template renders it.
    body = answer if answer in full else answer.strip()
    cut = full.rindex(body)
    x = tok.encode(full[:cut], add_special_tokens=False)
    y = tok.encode(body, add_special_tokens=False)
    return x, y


items = []
for teacher, recs in teacher_texts().items():
    for pid, r in recs.items():
        x, y = encode(probes[pid]["prompt"], r["text"])
        items.append(dict(teacher=teacher, pid=pid, x=x, y=y[:max_ans], n_full=len(y)))
if c.get("limit"):
    items = sorted(items, key=lambda it: -len(it["x"]) - len(it["y"]))[: c["limit"]]
print(f"{c['label']}: {len(items)} texts on {device}", flush=True)

cfg = AutoConfig.from_pretrained(c["repo"], revision=c["revision"])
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
t0 = time.time()
model = cls.from_pretrained(
    c["repo"],
    revision=c["revision"],
    dtype=torch.bfloat16,
    device_map={"": 0} if device == "cuda" else None,
    use_kernels=False,
    **extra,
).eval()
(out / f"{c['label']}.meta.json").write_text(
    json.dumps(
        dict(
            c,
            architecture=arch,
            transformers=transformers.__version__,
            torch=torch.__version__,
            n_texts=len(items),
            task_commit=os.environ.get("TASK_COMMIT"),
        ),
        indent=1,
    )
)
print(f"loaded in {time.time() - t0:.0f}s", flush=True)

# One text per forward: batched bf16 shifted losses by ~0.007 nats/token on a CPU
# test (shape-dependent kernels), comparable to near-base student-base gaps.
with open(out / f"{c['label']}.jsonl", "w") as f:
    for k, it in enumerate(items):
        a, n = len(it["x"]), len(it["y"])
        ids = torch.tensor([it["x"] + it["y"]], device=device)
        with torch.inference_mode():
            logits = model(input_ids=ids, use_cache=False).logits
            lp = torch.log_softmax(logits[0, a - 1 : a + n - 1].float(), -1)
            p = lp.exp()
            mu = (p * lp).sum(-1)
            sigma = ((p * lp * lp).sum(-1) - mu * mu).clamp(min=0).sqrt()
            logp = lp.gather(1, ids[0, a:, None])[:, 0]
        rec = dict(
            teacher=it["teacher"],
            pid=it["pid"],
            n_prefix=a,
            n_answer=n,
            n_answer_full=it["n_full"],
            logp=[round(v, 4) for v in logp.tolist()],
            mu=[round(v, 4) for v in mu.tolist()],
            sigma=[round(v, 4) for v in sigma.tolist()],
        )
        f.write(json.dumps(rec) + "\n")
        if k % 100 == 99 or k == len(items) - 1:
            f.flush()
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
            print(
                f"{k + 1}/{len(items)} {time.time() - t0:.0f}s peak {mem:.1f}GB",
                flush=True,
            )
print("DONE", flush=True)
