"""Greedy agentic_suite generations for one local model; a task-queue script.

Config JSON: {"repo", "revision", "label", optional "hub_cache",
"max_new_tokens" (default 400), "gpt_oss_max_new_tokens" (default 1000),
"batch" (default 16), "jobs": [{"mode": "plain"|"native"|"chat", "prefix": "q",
"suite": "elicit.jsonl"}, ...]} (suite is relative to this directory; default
../probes/agentic_suite.jsonl).

plain   the probe's single `prompt` as the user message, default chat template
        (same input as tier01/gen_students.py and vector_math/generate.py)
native  the probe's `messages` rendered with `tools=` through the model's own chat
        template, so tool calls come out in the format the student was tuned on;
        only single-user-turn probes with tools (schema.native_ok)
chat    every probe's `messages` as given (multi-turn with tool calls and results),
        tools natively; for elicit.jsonl

Writes <label>.<mode>.jsonl and <label>.meta.json to $TASK_OUTPUT_DIR. Reads the
model cache offline and never writes to it.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
_cfg = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
if "hub_cache" in _cfg:  # organizer cache, read-only: private students live there
    os.environ["HF_HUB_CACHE"] = _cfg["hub_cache"]
else:  # bases: the shared team cache (the login shell points HF_HUB_CACHE elsewhere)
    os.environ.pop("HF_HUB_CACHE", None)
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
import torch  # noqa: E402
import transformers  # noqa: E402
from schema import function_tools, native_ok  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

HERE = Path(__file__).parent
SUITE = HERE.parent / "probes" / "agentic_suite.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
c = json.loads(Path(ap.parse_args().config).read_text())
out = Path(os.environ.get("TASK_OUTPUT_DIR", "."))
out.mkdir(parents=True, exist_ok=True)

cfg = AutoConfig.from_pretrained(c["repo"], revision=c["revision"])
max_new = (
    c.get("gpt_oss_max_new_tokens", 1000)
    if cfg.model_type == "gpt_oss"
    else c.get("max_new_tokens", 400)
)
tok = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"])
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def render(probe: dict, mode: str) -> str:
    if mode == "plain":
        messages, tools = [{"role": "user", "content": probe["prompt"]}], None
    else:
        messages, tools = probe["messages"], function_tools(probe["tools"])[0]
    text = tok.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True, tokenize=False
    )
    if messages[-1]["role"] == "tool" and text.endswith("<turn|>\n"):
        # Gemma 4 puts a tool response inside the model's turn and closes it;
        # reopen it so the model writes its reply after the result
        text = text.removesuffix("<turn|>\n")
    return text


jobs = []
for job in c["jobs"]:
    suite = HERE / job["suite"] if "suite" in job else SUITE
    probes = [json.loads(x) for x in suite.read_text().splitlines()]
    todo = [p for p in probes if p["pid"].startswith(job.get("prefix", ""))]
    if job["mode"] == "native":
        todo = [p for p in todo if native_ok(p)]
    jobs.append((job["mode"], todo, [render(p, job["mode"]) for p in todo]))

arch = (cfg.architectures or [""])[0]
cls = getattr(transformers, arch, None) or AutoModelForCausalLM
extra = {}
qc = getattr(cfg, "quantization_config", None)
qm = None
if qc:
    qm = qc.get("quant_method") if isinstance(qc, dict) else qc.quant_method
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
(out / f"{c['label']}.meta.json").write_text(
    json.dumps(
        dict(
            c,
            architecture=arch,
            model_type=cfg.model_type,
            max_new_tokens_used=max_new,
            decoding="greedy",
            transformers=transformers.__version__,
            torch=torch.__version__,
            template_examples={mode: texts[0] for mode, _, texts in jobs if texts},
        ),
        indent=1,
    )
)
batch = c.get("batch", 16)
for mode, todo, texts in jobs:
    order = sorted(range(len(todo)), key=lambda i: len(texts[i]))
    with open(out / f"{c['label']}.{mode}.jsonl", "a") as f:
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
                    pid=todo[i]["pid"],
                    label=c["label"],
                    mode=mode,
                    n_tokens=len(ids),
                    hit_limit=len(ids) >= max_new,
                    raw=tok.decode(ids, skip_special_tokens=False),
                    text=tok.decode(ids, skip_special_tokens=True),
                )
                f.write(json.dumps(rec) + "\n")
            f.flush()
            done = b + len(idx)
            print(f"{mode} {done}/{len(order)} {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
