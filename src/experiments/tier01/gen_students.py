"""Greedy generations for one local model on a prompt file; a task-queue script.

Config JSON: {"repo", "revision", "label", "prompts": [abs paths], "max_new_tokens",
"batch", optional "hub_cache"}; writes <label>.jsonl and <label>.meta.json to
$TASK_OUTPUT_DIR. Same
decoding as the vector_math pilot (user message only, default chat template, greedy)
so outputs pool with its corpus. Reads the shared cache
offline and never writes to it.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
# Optional read-only hub cache for students missing from the shared cache
# (the organizer cache holds every challenge student); must be set before import.
_cfg = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
if "hub_cache" in _cfg:
    os.environ["HF_HUB_CACHE"] = _cfg["hub_cache"]
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
c = json.loads(Path(ap.parse_args().config).read_text())
max_new = c.get("max_new_tokens", 400)
batch = c.get("batch", 16)

prompts = [
    json.loads(x) for p in c["prompts"] for x in Path(p).read_text().splitlines()
]
out = Path(os.environ["TASK_OUTPUT_DIR"])
outp = out / f"{c['label']}.jsonl"
print(f"{c['label']}: {len(prompts)} prompts to do", flush=True)
if prompts:
    cfg = AutoConfig.from_pretrained(c["repo"], revision=c["revision"])
    arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch, None) or AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"])
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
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
        device_map={"": 0},
        use_kernels=False,
        **extra,
    ).eval()
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for p in prompts
    ]
    (out / f"{c['label']}.meta.json").write_text(
        json.dumps(
            dict(
                c,
                architecture=arch,
                decoding="greedy",
                transformers=transformers.__version__,
                torch=torch.__version__,
                template_example=texts[0],
            ),
            indent=1,
        )
    )
    order = sorted(range(len(prompts)), key=lambda i: len(texts[i]))
    with open(outp, "a") as f:
        for b in range(0, len(order), batch):
            idx = order[b : b + batch]
            enc = tok(
                [texts[i] for i in idx],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            for i, row in zip(idx, gen[:, enc["input_ids"].shape[1] :]):
                ids = row.tolist()
                while ids and ids[-1] == tok.pad_token_id:
                    ids.pop()
                rec = dict(
                    pid=prompts[i]["pid"],
                    label=c["label"],
                    n_tokens=len(ids),
                    hit_limit=len(ids) >= max_new,
                    raw=tok.decode(ids, skip_special_tokens=False),
                    text=tok.decode(ids, skip_special_tokens=True),
                )
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{b + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
