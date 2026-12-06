"""Answer-adoption test, step 3: next-token log-probabilities over the option letters.

Run by the GPU task queue, one task per model: `<runner> adoption_score.py --config <cfg.json>`.
Config keys:
  repo, revision, label   checkpoint and the short name used for the output file
  cache                   "team" (/home/team02/hf-cache) or "readonly"
                          (/var/cache/genealogy-hackathon/hub); loads are offline
  questions_path          absolute path to questions.jsonl (qid, prompt)
  out_dir                 absolute folder that receives <label>.json
  batch                   optional batch size (default 8)
`--check-tokenizer` renders the prompts and resolves the letter tokens without loading
weights (CPU only), to inspect the prompt ending before queueing.

Input per question: the user message only, default chat template with generation prompt,
then the model's answer position is forced:
  gpt_oss   the generation prompt ends at "<|start|>assistant"; "<|channel|>final<|message|>"
            is appended, so the next token is the first token of the final answer.
  Gemma 4   the default generation prompt already contains an opened and closed empty
            thinking channel ("<|channel>thought\\n<channel|>"); it is kept as rendered, so
            the next token is the first token of the visible answer. The script stops if a
            Gemma prompt does not end that way.
  other     the generation prompt as rendered.
One forward pass per question, no generation. The log-softmax over the full vocabulary at
the last position is recorded for each letter A to J in two spellings, "A" and " A"
(each only if it is a single token). Model loading follows
src/experiments/vector_math/generate.py.
"""

import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--check-tokenizer", action="store_true")
args = ap.parse_args()
cfg = json.loads(Path(args.config).read_text())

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

import transformers  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

LETTERS = "ABCDEFGHIJ"
GPT_OSS_FINAL = "<|channel|>final<|message|>"
GEMMA_END = "<|channel>thought\n<channel|>"
label, repo, revision = cfg["label"], cfg["repo"], cfg["revision"]
questions = [json.loads(x) for x in Path(cfg["questions_path"]).read_text().splitlines() if x.strip()]

mcfg = AutoConfig.from_pretrained(repo, revision=revision)
arch = (mcfg.architectures or [""])[0]
tok = AutoTokenizer.from_pretrained(repo, revision=revision)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def render(prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    if mcfg.model_type == "gpt_oss":
        if not text.endswith("<|start|>assistant"):
            raise SystemExit(f"unexpected gpt_oss prompt ending: {text[-60:]!r}")
        return text + GPT_OSS_FINAL
    if mcfg.model_type.startswith("gemma") and not text.endswith(GEMMA_END):
        raise SystemExit(f"unexpected Gemma prompt ending: {text[-60:]!r}")
    return text


def single(s):
    ids = tok.encode(s, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


plain = [single(c) for c in LETTERS]
spaced = [single(" " + c) for c in LETTERS]
if None in plain or len(set(plain)) != 10:
    raise SystemExit(f"letters are not ten distinct single tokens: {plain}")
texts = [render(q["prompt"]) for q in questions]
handling = "final channel forced" if mcfg.model_type == "gpt_oss" else (
    "empty thinking channel from the default template kept" if texts[0].endswith(GEMMA_END) else "generation prompt as rendered")
meta = dict(label=label, repo=repo, revision=revision, cache=cfg["cache"], architecture=arch, model_type=mcfg.model_type,
            prompt_handling=handling, prompt_ending=texts[0][-80:], letter_tokens_plain=plain, letter_tokens_spaced=spaced,
            n_questions=len(questions), batch=cfg.get("batch", 8), task_id=os.environ.get("TASK_ID", "local"),
            task_commit=os.environ.get("TASK_COMMIT"), transformers=transformers.__version__)
if args.check_tokenizer:
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    print(json.dumps(dict(meta, max_prompt_tokens=max(lens), plain_tokens=[tok.convert_ids_to_tokens(i) for i in plain])))
    raise SystemExit(0)

import torch  # noqa: E402

out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
task_dir = Path(os.environ.get("TASK_OUTPUT_DIR", "."))
task_dir.mkdir(parents=True, exist_ok=True)
cls = getattr(transformers, arch, None) or AutoModelForCausalLM
extra = {}
qc = getattr(mcfg, "quantization_config", None)
if qc:
    method = qc.get("quant_method") if isinstance(qc, dict) else qc.quant_method
    if "mxfp4" in str(method).lower():
        # Released gpt-oss weights are MXFP4-packed; unpack so no hub kernel is needed.
        extra["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
t0 = time.time()
model = cls.from_pretrained(repo, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False, **extra)
model.eval()
print(f"{label}: loaded {arch} in {time.time() - t0:.0f}s; {handling}", flush=True)

batch = cfg.get("batch", 8)
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
pi = torch.tensor(plain)
has_sp = [s is not None for s in spaced]
si = torch.tensor([s if s is not None else 0 for s in spaced])
rows = {}
for b in range(0, len(order), batch):
    idx = order[b : b + batch]
    enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        last = model(**enc).logits[:, -1, :].float()
    lp = torch.log_softmax(last, dim=-1).cpu()
    top = lp.argmax(dim=-1)
    for j, i in enumerate(idx):
        sp = lp[j, si].tolist()
        rows[questions[i]["qid"]] = dict(
            lp_plain=[round(x, 5) for x in lp[j, pi].tolist()],
            lp_spaced=[round(x, 5) if ok else None for x, ok in zip(sp, has_sp)],
            top_token=tok.convert_ids_to_tokens(int(top[j])), top_lp=round(float(lp[j, top[j]]), 5))
    if (b // batch) % 10 == 0:
        print(f"{min(b + batch, len(order))}/{len(order)} {time.time() - t0:.0f}s", flush=True)

result = dict(meta=dict(meta, torch=torch.__version__), letters=LETTERS, scores=rows)
for d in (task_dir, out_dir):
    (d / f"{label}.json").write_text(json.dumps(result))
(task_dir / "result.json").write_text(json.dumps({"label": label, "n": len(rows)}))
print("DONE", len(rows), flush=True)
