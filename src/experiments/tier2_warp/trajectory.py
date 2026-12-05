"""WARP pseudo-trajectory: per-text NLL along base + a * (student - base) (queue task).

WARP (arXiv 2607.01686) scores probe sample i at LERP pseudo-checkpoint t by
m_it = <-grad l_i(theta_t), v_t> / |v_t| with v_t = (1 - a_t) * dW. The direction
is dW / |dW| at every t, so m_it = -(dl_i/da) / |dW|: a directional derivative that
finite differences of per-text loss across the alpha grid give without backward passes.

Config JSON: {"repo", "revision" (student), "base_repo", "base_revision", "label",
"tokenizer_repo", "tokenizer_revision" (the base's), "alphas", "max_answer_tokens"
(default 1024), "limit" (smoke: only the N shortest texts)}.
Texts are the tier01 corpus teacher answers, encoded as in
tier01_dataset_inference/score.py. Writes <label>.jsonl to $TASK_OUTPUT_DIR:
teacher, pid, n_answer, nll (mean answer NLL per alpha) and <label>.meta.json with
|dW| and the per-parameter-group squared norms.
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
    full = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-05", full)
    body = answer if answer in full else answer.strip()
    cut = full.rindex(body)
    x = tok.encode(full[:cut], add_special_tokens=False)
    y = tok.encode(body, add_special_tokens=False)
    return x, y


items = []
for teacher, recs in teacher_texts().items():
    for pid, r in recs.items():
        x, y = encode(probes[pid]["prompt"], r["text"])
        items.append(dict(teacher=teacher, pid=pid, x=x, y=y[:max_ans]))
if c.get("limit"):
    items = sorted(items, key=lambda it: len(it["x"]) + len(it["y"]))[: c["limit"]]
print(f"{c['label']}: {len(items)} texts", flush=True)


def load(repo, rev):
    cfg = AutoConfig.from_pretrained(repo, revision=rev)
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
    return cls.from_pretrained(
        repo,
        revision=rev,
        dtype=torch.bfloat16,
        device_map={"": 0},
        use_kernels=False,
        **extra,
    ).eval()


def canon(name):
    return re.sub(r"^(model\.)?(language_model\.)?(model\.)?", "", name)


t0 = time.time()
# Base on GPU first (dequantises gpt-oss MXFP4), then park its weights on CPU.
base = load(c["base_repo"], c["base_revision"])
base_sd = {
    canon(k): v.detach().to("cpu", copy=True) for k, v in base.named_parameters()
}
del base
torch.cuda.empty_cache()
model = load(c["repo"], c["revision"])
params = dict(model.named_parameters())
missing = [k for k in params if canon(k) not in base_sd]
if missing:
    raise KeyError(
        f"student params without a base match: {missing[:5]} (+{len(missing) - 5})"
    )
stud_sd = {k: p.detach().to("cpu", copy=True) for k, p in params.items()}
groups = {}
for k, p in stud_sd.items():
    b = base_sd[canon(k)]
    if b.shape != p.shape:
        raise ValueError(f"{k}: base {tuple(b.shape)} vs student {tuple(p.shape)}")
    g = re.sub(r"\.\d+\.", ".*.", canon(k))
    groups[g] = groups.get(g, 0.0) + float(((p.float() - b.float()) ** 2).sum())
dw_norm = sum(groups.values()) ** 0.5
print(f"loaded in {time.time() - t0:.0f}s, |dW| = {dw_norm:.4f}", flush=True)
(out / f"{c['label']}.meta.json").write_text(
    json.dumps(
        dict(
            c,
            dw_norm=dw_norm,
            dw_sq_by_group=groups,
            n_texts=len(items),
            transformers=transformers.__version__,
            task_commit=os.environ.get("TASK_COMMIT"),
        ),
        indent=1,
    )
)


@torch.no_grad()
def set_alpha(a):
    # Chunked so float32 temporaries of the 31B embedding fit beside the model.
    step = 1 << 26
    for k, p in params.items():
        pv, bv, sv = p.view(-1), base_sd[canon(k)].view(-1), stud_sd[k].view(-1)
        for i in range(0, pv.numel(), step):
            b = bv[i : i + step].to(p.device, torch.float32)
            s = sv[i : i + step].to(p.device, torch.float32)
            pv[i : i + step].copy_(torch.lerp(b, s, a))


nll = [[] for _ in items]
for a in c["alphas"]:
    set_alpha(float(a))
    for k, it in enumerate(items):
        n0, n = len(it["x"]), len(it["y"])
        ids = torch.tensor([it["x"] + it["y"]], device="cuda")
        with torch.inference_mode():
            logits = model(input_ids=ids, use_cache=False).logits
            lp = torch.log_softmax(logits[0, n0 - 1 : n0 + n - 1].float(), -1)
            nll[k].append(-float(lp.gather(1, ids[0, n0:, None]).mean()))
    print(f"alpha {a}: {time.time() - t0:.0f}s", flush=True)

with open(out / f"{c['label']}.jsonl", "w") as f:
    for it, v in zip(items, nll):
        f.write(
            json.dumps(
                dict(
                    teacher=it["teacher"],
                    pid=it["pid"],
                    n_answer=len(it["y"]),
                    nll=[round(x, 5) for x in v],
                )
            )
            + "\n"
        )
print("DONE", flush=True)
