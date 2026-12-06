"""Greedy generations on selected pilot prompts, as one task-queue job per model.

Run by the GPU task queue: `<runner> generate.py --config <config.json>`.
Config keys:
  repo, revision, label   checkpoint to load and the short name used for output files
  cache                   "team" (/home/team02/hf-cache) or "readonly"
                          (/var/cache/genealogy-hackathon/hub); loads are offline
  capabilities            prompt capabilities to run, in order, e.g. ["math", "agentic"]
  max_new_tokens          per-capability limit, e.g. {"math": 800, "agentic": 400}
  gpt_oss_max_new_tokens  limit used for every capability when model_type is gpt_oss
  prompts_path            absolute path to prompts.jsonl
  gen_dir                 absolute path of the folder to append <label>.jsonl rows to
  batch                   optional batch size (default 25)

Input per prompt is the user message only, rendered with the default chat template
and generation prompt. Decoding is greedy. Rows already present in
gen_dir/<label>.jsonl are skipped, so a task can be re-queued. Output rows keep the
raw decoded text including channel and tool-call tokens.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
cfg = json.loads(Path(ap.parse_args().config).read_text())

# Cache selection must happen before huggingface_hub is imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("TRANSFORMERS_CACHE", None)
if cfg["cache"] == "readonly":
    os.environ["HF_HUB_CACHE"] = "/var/cache/genealogy-hackathon/hub"
elif cfg["cache"] == "team":
    os.environ.pop("HF_HUB_CACHE", None)
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
else:
    raise SystemExit(f"unknown cache {cfg['cache']!r}")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

label = cfg["label"]
repo, revision = cfg["repo"], cfg["revision"]
caps = cfg["capabilities"]
gen_dir = Path(cfg["gen_dir"])
gen_dir.mkdir(parents=True, exist_ok=True)
out_dir = Path(os.environ.get("TASK_OUTPUT_DIR", "."))
out_dir.mkdir(parents=True, exist_ok=True)
task_id = os.environ.get("TASK_ID", "local")
shared = gen_dir / f"{label}.jsonl"

prompts = [json.loads(x) for x in Path(cfg["prompts_path"]).read_text().splitlines()]
prompts = [p for p in prompts if p["capability"] in caps]
done = set()
if shared.exists():
    done = {json.loads(x)["pid"] for x in shared.read_text().splitlines() if x.strip()}
prompts = [p for p in prompts if p["pid"] not in done]
print(
    f"{label}: {len(prompts)} prompts to do ({len(done)} already present)", flush=True
)
if not prompts:
    (out_dir / "result.json").write_text(json.dumps({"label": label, "new_rows": 0}))
    raise SystemExit(0)

mcfg = AutoConfig.from_pretrained(repo, revision=revision)
arch = (mcfg.architectures or [""])[0]
limits = dict(cfg["max_new_tokens"])
if mcfg.model_type == "gpt_oss":
    limits = {c: cfg.get("gpt_oss_max_new_tokens", 1500) for c in caps}
cls = getattr(transformers, arch, None) or AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(repo, revision=revision)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

extra = {}
qc = getattr(mcfg, "quantization_config", None)
if qc:
    method = qc.get("quant_method") if isinstance(qc, dict) else qc.quant_method
    if "mxfp4" in str(method).lower():
        # Released gpt-oss weights are MXFP4-packed; unpack so no hub kernel is needed.
        extra["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
t0 = time.time()
model = cls.from_pretrained(
    repo,
    revision=revision,
    dtype=torch.bfloat16,
    device_map={"": 0},
    use_kernels=False,
    **extra,
)
model.eval()
print(f"loaded {arch} in {time.time() - t0:.0f}s; limits={limits}", flush=True)


def render(prompt):
    messages = [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


texts = [render(p["prompt"]) for p in prompts]
meta = dict(
    label=label,
    repo=repo,
    revision=revision,
    cache=cfg["cache"],
    architecture=arch,
    model_type=mcfg.model_type,
    decoding="greedy",
    max_new_tokens=limits,
    batch=cfg.get("batch", 25),
    capabilities=caps,
    task_id=task_id,
    task_commit=os.environ.get("TASK_COMMIT"),
    transformers=transformers.__version__,
    torch=torch.__version__,
    template_example=texts[0],
)
(out_dir / f"{label}.meta.json").write_text(json.dumps(meta, indent=1))

batch = cfg.get("batch", 25)
n = 0
with open(out_dir / f"{label}.jsonl", "a") as f_local, open(shared, "a") as f_shared:
    for cap in caps:  # capabilities in the configured order (math before agentic)
        idx_cap = [i for i in range(len(prompts)) if prompts[i]["capability"] == cap]
        idx_cap.sort(key=lambda i: len(texts[i]))  # shortest first limits padding
        for b in range(0, len(idx_cap), batch):
            idx = idx_cap[b : b + batch]
            enc = tok(
                [texts[i] for i in idx],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=limits[cap],
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            for i, row in zip(idx, new):
                ids = row.tolist()
                while ids and ids[-1] == tok.pad_token_id:
                    ids.pop()
                line = json.dumps(
                    dict(
                        pid=prompts[i]["pid"],
                        label=label,
                        capability=cap,
                        max_new_tokens=limits[cap],
                        n_tokens=len(ids),
                        hit_limit=len(ids) >= limits[cap],
                        raw=tok.decode(ids, skip_special_tokens=False),
                        text=tok.decode(ids, skip_special_tokens=True),
                    )
                )
                f_local.write(line + "\n")
                f_shared.write(line + "\n")
                n += 1
            f_local.flush()
            f_shared.flush()
            progress = f"{min(b + batch, len(idx_cap))}/{len(idx_cap)}"
            print(f"{cap}: {progress} {time.time() - t0:.0f}s", flush=True)

meta_shared = gen_dir / f"{label}.meta.json"
if meta_shared.exists():  # keep an earlier run's meta; store this run's beside it
    meta_shared = gen_dir / f"{label}.meta.{task_id[:8]}.json"
shutil.copyfile(out_dir / f"{label}.meta.json", meta_shared)
(out_dir / "result.json").write_text(json.dumps({"label": label, "new_rows": n}))
print("DONE", n, flush=True)
