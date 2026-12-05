"""Per-text loss of teacher answers under one model, as one task-queue job per model.

Run by the GPU task queue: `<runner> loss_gain.py --config <config.json>`.
For every (teacher, prompt) with a non-empty visible teacher answer in
`teacher_gen_dir/teacher_<name>.jsonl`, compute the mean next-token cross-entropy of
the answer given the prompt, with the answer placed after the generation prompt of
the model's own chat template (plus the final-channel header for gpt_oss; Gemma 4
keeps the empty thinking channel of its generation prompt). Only answer tokens are
scored; no end-of-turn token is scored. Batch size 1, bfloat16.

The loss itself is `nll()` from the teammate script
`src/experiments/reference_nll/score.py`, so numbers are comparable with that work.
This file adds: the pilot texts, the assistant-turn boundary taken from the chat
template, both weight caches, and per-capability output.

Config keys:
  label, repo, revision   checkpoint and the short name used for output files
  cache                   "team" (/home/team02/hf-cache) or "readonly"
                          (/var/cache/genealogy-hackathon/hub); loads are offline
  prompts_path            absolute path to prompts.jsonl (pid, capability, prompt)
  teacher_gen_dir         absolute path to the folder with teacher_<name>.jsonl
  out_dir                 absolute path; <label>.jsonl and <label>.meta.json are
                          written there when the task has finished
  max_answer_tokens       optional, default 2048
  dry_run                 optional; tokenise only, no model load, no GPU

Output rows: teacher, pid, capability, loss (mean nats per answer token), n_tokens,
truncated, ids_sha256 (hash of prefix and answer token ids, for pairing checks).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
SENTINEL = "GENEALOGY_ASSISTANT_BOUNDARY_SENTINEL_91827"


def load_texts(prompts_path, teacher_gen_dir):
    prompts = {}
    for line in Path(prompts_path).read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            prompts[p["pid"]] = p
    texts, hashes = [], {}
    for teacher in TEACHERS:
        path = Path(teacher_gen_dir) / f"teacher_{teacher}.jsonl"
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        seen = set()
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            answer = (r.get("text") or "").strip()
            if not answer or r["pid"] not in prompts or r["pid"] in seen:
                continue
            seen.add(r["pid"])
            p = prompts[r["pid"]]
            texts.append(
                dict(
                    teacher=teacher,
                    pid=r["pid"],
                    capability=p["capability"],
                    prompt=p["prompt"],
                    answer=answer,
                )
            )
    texts.sort(key=lambda t: (t["teacher"], t["pid"]))
    return texts, hashes


def assistant_prefix(tok, prompt):
    """Token text that precedes the assistant's answer, checked against the template."""
    user = [{"role": "user", "content": prompt}]
    generation = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    completed = tok.apply_chat_template(
        user + [{"role": "assistant", "content": SENTINEL}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if completed.count(SENTINEL) != 1:
        raise ValueError("Chat template did not place the assistant turn exactly once")
    prefix = completed.split(SENTINEL)[0]
    if prefix == generation:
        kind = "generation_prompt"
    elif prefix == generation + "<|channel|>final<|message|>":
        kind = "generation_prompt+final_channel"
    elif generation == prefix + "<|channel>thought\n<channel|>":
        # Gemma 4: the generation prompt opens and closes an empty thinking channel,
        # which the template leaves out of a completed assistant turn. Score the
        # answer after the generation prompt: this is what students see at inference
        # and what the teammate's reference_nll scoring used.
        prefix = generation
        kind = "generation_prompt_with_empty_thought_channel"
    else:
        raise ValueError(
            "Assistant-turn prefix is neither the generation prompt nor the gpt_oss "
            f"final channel; inspect the template. Tail: {prefix[-120:]!r}"
        )
    return prefix, kind


def encode(tok, prompt, answer, limit):
    prefix, kind = assistant_prefix(tok, prompt)
    x = tok.encode(prefix, add_special_tokens=False)
    full = tok.encode(answer, add_special_tokens=False)
    y = full[:limit]
    if not x or not y:
        raise ValueError("Empty prefix or answer tokens")
    sha = hashlib.sha256(json.dumps([x, y]).encode()).hexdigest()
    return x, y, len(full) > limit, sha, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())

    # Cache selection must happen before huggingface_hub is imported.
    os.environ["HF_HUB_OFFLINE"] = "1"
    for key in ("TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE"):
        os.environ.pop(key, None)
    if cfg["cache"] == "readonly":
        os.environ["HF_HUB_CACHE"] = "/var/cache/genealogy-hackathon/hub"
    elif cfg["cache"] == "team":
        os.environ.pop("HF_HUB_CACHE", None)
        os.environ["HF_HOME"] = "/home/team02/hf-cache"
    else:
        raise SystemExit(f"unknown cache {cfg['cache']!r}")
    dry = bool(cfg.get("dry_run"))
    if dry:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    label, repo, revision = cfg["label"], cfg["repo"], cfg["revision"]
    limit = int(cfg.get("max_answer_tokens", 2048))
    texts, hashes = load_texts(cfg["prompts_path"], cfg["teacher_gen_dir"])
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    mcfg = AutoConfig.from_pretrained(repo, revision=revision)
    arch = (mcfg.architectures or [""])[0]

    encoded, kinds = [], set()
    for t in texts:
        x, y, truncated, sha, kind = encode(tok, t["prompt"], t["answer"], limit)
        kinds.add(kind)
        encoded.append((x, y, truncated, sha))
    counts = {}
    for t in texts:
        counts[t["capability"]] = counts.get(t["capability"], 0) + 1
    meta = dict(
        label=label,
        repo=repo,
        revision=revision,
        cache=cfg["cache"],
        architecture=arch,
        model_type=mcfg.model_type,
        n_texts=len(texts),
        n_texts_per_capability=counts,
        n_truncated=sum(e[2] for e in encoded),
        answer_tokens=sum(len(e[1]) for e in encoded),
        max_answer_tokens=limit,
        boundary=sorted(kinds),
        prefix_tail_example=tok.decode(encoded[0][0][-12:]),
        teacher_file_sha256=hashes,
        transformers=transformers.__version__,
        task_id=os.environ.get("TASK_ID", "local"),
        task_commit=os.environ.get("TASK_COMMIT"),
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "teacher_file_sha256"}), flush=True)
    if dry:
        return

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_nll"))
    from score import nll  # teammate's completion-only loss, FP32 cross-entropy

    extra = {}
    qc = getattr(mcfg, "quantization_config", None)
    if qc:
        method = qc.get("quant_method") if isinstance(qc, dict) else qc.quant_method
        if "mxfp4" in str(method).lower():
            # Released gpt-oss weights are MXFP4-packed; unpack so no hub kernel is needed.
            extra["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
    cls = getattr(transformers, arch, None) or AutoModelForCausalLM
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
    print(f"loaded {arch} in {time.time() - t0:.0f}s", flush=True)

    out_dir = Path(os.environ.get("TASK_OUTPUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)
    local = out_dir / f"{label}.jsonl"
    t0 = time.time()
    with open(local, "w") as f:
        for i, (t, (x, y, truncated, sha)) in enumerate(zip(texts, encoded)):
            losses = nll(model, x, y)
            mean = sum(losses) / len(losses)
            if i == 0:
                # Check the first loss against the model's own loss, as the teammate does.
                ids = torch.tensor([x + y], device=model.get_input_embeddings().weight.device)
                labels = ids.clone()
                labels[:, : len(x)] = -100
                with torch.inference_mode():
                    builtin = model(input_ids=ids, labels=labels, use_cache=False).loss.item()
                if abs(builtin - mean) > 2e-3:
                    raise ValueError(f"Built-in loss mismatch: {builtin} vs {mean}")
            row = dict(
                teacher=t["teacher"],
                pid=t["pid"],
                capability=t["capability"],
                loss=mean,
                n_tokens=len(y),
                truncated=truncated,
                ids_sha256=sha,
            )
            f.write(json.dumps(row) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(texts)} loss {mean:.4f} {time.time() - t0:.0f}s", flush=True)
    meta["seconds"] = round(time.time() - t0, 1)
    meta["torch"] = torch.__version__
    (out_dir / f"{label}.meta.json").write_text(json.dumps(meta, indent=1))

    # Publish only complete files: the rows first, the meta file last.
    shared = Path(cfg["out_dir"])
    shared.mkdir(parents=True, exist_ok=True)
    tmp = shared / f".{label}.jsonl.tmp"
    shutil.copyfile(local, tmp)
    tmp.replace(shared / f"{label}.jsonl")
    shutil.copyfile(out_dir / f"{label}.meta.json", shared / f"{label}.meta.json")
    print(f"done: {len(texts)} texts in {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
