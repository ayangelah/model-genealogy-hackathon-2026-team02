"""Completion-only teacher-forced NLL and strict paired aggregation.

Input JSONL: prompt_id, teacher, prompt, response. Model revisions are mandatory.
No answer key is read by this module.
"""

import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path


def aggregate(rows, students, teachers, prompt_ids):
    expected = {(s, t, p) for s in students for t in teachers for p in prompt_ids}
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        key = (row["student"], row["teacher"], row["prompt_id"])
        if key in seen or key not in expected:
            raise ValueError(f"Duplicate or unexpected pair: {key}")
        seen.add(key)
        delta = row["reference_nll"] - row["student_nll"]
        if not math.isfinite(delta) or row["response_tokens"] <= 0:
            raise ValueError("Invalid score")
        groups[key[:2]].append(delta)
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} score pairs")
    return {
        s: sorted(
            [
                {
                    "teacher": t,
                    "mean_nll_drop": sum(groups[s, t]) / len(groups[s, t]),
                    "n": len(groups[s, t]),
                }
                for t in teachers
            ],
            key=lambda x: (-x["mean_nll_drop"], x["teacher"]),
        )
        for s in students
    }


def encode(tokenizer, prompt, response, limit=2048):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # Freeze the generation prefix and response boundary, and use the exact same
    # token IDs for reference and student. No EOS or template suffix is scored.
    x = tokenizer.encode(prefix, add_special_tokens=False)
    y = tokenizer.encode(response, add_special_tokens=False)[:limit]
    if not x or not y:
        raise ValueError("Empty prefix or completion")
    return x, y


def nll(model, prefix, response):
    import torch
    import torch.nn.functional as F

    ids = torch.tensor(
        [prefix + response], device=model.get_input_embeddings().weight.device
    )
    # Keep only completion logits where supported; cross-entropy is evaluated
    # in FP32 in chunks to avoid a full FP32 vocabulary-by-sequence allocation.
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=False, logits_to_keep=len(response) + 1)
        logits = out.logits[0, -len(response) - 1 : -1]
        labels = ids[0, -len(response) :].to(logits.device)
        losses = []
        for i in range(0, len(response), 32):
            losses.extend(
                F.cross_entropy(
                    logits[i : i + 32].float(), labels[i : i + 32], reduction="none"
                )
                .cpu()
                .tolist()
            )
    return losses


def main():
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"]:
        os.environ.pop(key, None)
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    target = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["tokenizer"]["repo"],
        revision=cfg["tokenizer"]["revision"],
        local_files_only=True,
    )
    cls = (
        AutoModelForImageTextToText
        if target.get("multimodal")
        else AutoModelForCausalLM
    )
    options = {}
    if target.get("dequantize_mxfp4"):
        import transformers

        options["quantization_config"] = getattr(transformers, "Mxfp4Config")(
            dequantize=True
        )
    if target.get("config_reference"):
        from transformers import AutoConfig

        cref = target["config_reference"]
        options["config"] = AutoConfig.from_pretrained(
            cref["repo"], revision=cref["revision"], local_files_only=True
        )
    if cfg.get("gpu_memory_gib"):
        assert torch.cuda.device_count() == 2, (
            "Llama scoring requires two reserved GPUs"
        )
        options["max_memory"] = {i: f"{cfg['gpu_memory_gib']}GiB" for i in range(2)}
    if target.get("weights_only"):
        from llama_loader import load_weights_only

        model = load_weights_only(target, options["config"], options["max_memory"])
    else:
        model = cls.from_pretrained(
            target["repo"],
            revision=target["revision"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            **options,
        )
    device_map = getattr(model, "hf_device_map", {})
    assert isinstance(device_map, dict)
    if cfg.get("gpu_memory_gib") and any(
        str(d) in ("cpu", "disk") for d in device_map.values()
    ):
        raise RuntimeError("Scoring must remain on the two reserved GPUs")
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    destination = Path(cfg["output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.exists():
        for line in destination.read_text().splitlines():
            r = json.loads(line)
            assert (
                r["config_sha256"]
                == hashlib.sha256(args.config.read_bytes()).hexdigest()
            )
            done.add((r["teacher"], r["prompt_id"]))
    with destination.open("a") as f:
        for line in Path(cfg["responses"]).read_text().splitlines():
            r = json.loads(line)
            if (r["teacher"], r["prompt_id"]) in done:
                continue
            prefix, response = encode(tokenizer, r["prompt"], r["response"])
            started = time.monotonic()
            losses = nll(model, prefix, response)
            if cfg.get("validate_builtin_loss") or (
                cfg.get("validate_first_score") and not done
            ):
                ids = torch.tensor(
                    [prefix + response],
                    device=next(model.parameters()).device,
                )
                labels = ids.clone()
                labels[:, : len(prefix)] = -100
                with torch.inference_mode():
                    builtin = model(
                        input_ids=ids, labels=labels, use_cache=False
                    ).loss.item()
                if abs(builtin - sum(losses) / len(losses)) > 2e-3:
                    raise ValueError(
                        f"Built-in loss mismatch: {builtin} vs "
                        f"{sum(losses) / len(losses)}"
                    )
            elapsed = time.monotonic() - started
            record = {
                **r,
                "model": target,
                "tokenizer": cfg["tokenizer"],
                "input_ids": prefix,
                "response_ids": response,
                "token_nll": losses,
                "nll": sum(losses) / len(losses),
                "response_tokens": len(losses),
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                "elapsed_seconds": elapsed,
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "task_commit": os.environ.get("TASK_COMMIT"),
                "torch_version": torch.__version__,
                "reserved_gpus": os.environ.get("TASK_RESERVED_GPUS"),
                "activation_checkpointing": {"backbone": False, "head": False},
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
            done.add((r["teacher"], r["prompt_id"]))
            print(
                json.dumps(
                    {
                        "completed": len(done),
                        "nll": record["nll"],
                        "seconds": elapsed,
                        "peak_allocated_GB": torch.cuda.max_memory_allocated() / 1e9,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
