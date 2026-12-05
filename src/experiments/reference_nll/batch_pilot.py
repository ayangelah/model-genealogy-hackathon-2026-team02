"""Queue-run BF16 inference batching pilot; no answer keys or teacher calls."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from score import encode, nll


def batch_nll(model, examples, pad_id):
    import torch
    import torch.nn.functional as F

    device = model.get_input_embeddings().weight.device
    length = max(len(x) + len(y) for x, y in examples)
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, (x, y) in enumerate(examples):
        ids[row, -len(x) - len(y) :] = torch.tensor(x + y, device=device)
        mask[row, -len(x) - len(y) :] = 1
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    keep = max(len(y) for _, y in examples) + 1
    with torch.inference_mode():
        logits = model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=keep,
        ).logits
        result = []
        for row, (_, y) in enumerate(examples):
            selected = logits[row, -len(y) - 1 : -1]
            targets = ids[row, -len(y) :]
            losses = torch.cat(
                [
                    F.cross_entropy(
                        selected[i : i + 32].float(),
                        targets[i : i + 32],
                        reduction="none",
                    )
                    for i in range(0, len(y), 32)
                ]
            )
            result.append(losses.cpu().tolist())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    remaining = cfg["deadline_epoch"] - time.time()
    if remaining <= 0:
        return
    if not args.worker:
        try:
            subprocess.run(
                [sys.executable, __file__, "--config", str(args.config), "--worker"],
                timeout=remaining,
                check=True,
            )
        except subprocess.TimeoutExpired:
            print(
                "Five-minute pilot deadline reached; partial JSONL preserved",
                flush=True,
            )
        return
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"]:
        os.environ.pop(key, None)
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    ref = json.loads(
        (Path(__file__).with_name("configs") / cfg["reference_config"]).read_text()
    )
    target = ref["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        ref["tokenizer"]["repo"],
        revision=ref["tokenizer"]["revision"],
        local_files_only=True,
    )
    options = {}
    if target.get("dequantize_mxfp4"):
        options["quantization_config"] = getattr(transformers, "Mxfp4Config")(
            dequantize=True
        )
    cls = (
        AutoModelForImageTextToText
        if target.get("multimodal")
        else AutoModelForCausalLM
    )
    model = cls.from_pretrained(
        target["repo"],
        revision=target["revision"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        **options,
    )
    model.eval()
    model.gradient_checkpointing_disable()
    assert not model.is_gradient_checkpointing
    assert tokenizer is not None
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    assert pad_id is not None
    rows = [
        json.loads(line) for line in Path(ref["responses"]).read_text().splitlines()
    ]
    encoded = [encode(tokenizer, r["prompt"], r["response"]) for r in rows]
    order = sorted(
        range(len(rows)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1])
    )
    sample_count = 16
    representative = [
        order[round(i * (len(order) - 1) / (sample_count - 1))]
        for i in range(sample_count)
    ]
    workloads = {"representative": representative, "longest": order[-sample_count:]}
    output = Path(cfg["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Pilot output already exists")
    measurements: list[dict[str, Any]] = []
    for workload, indices in workloads.items():
        if workload != cfg["workload"]:
            continue
        examples = [encoded[i] for i in indices]
        original = nll(model, *examples[0])
        candidate = batch_nll(model, examples[:1], pad_id)[0]
        original_difference = max(
            abs(a - b) for a, b in zip(original, candidate, strict=True)
        )
        if original_difference > 0.002:
            raise RuntimeError(f"Production NLL mismatch: {original_difference}")
        baseline = None
        for batch_size in [1, 2, 4, 8, 16]:
            if time.time() > cfg["deadline_epoch"] - 10:
                break
            record: dict[str, Any] = {
                "production_max_token_nll_difference": original_difference,
                "model": target["repo"],
                "revision": target["revision"],
                "workload": workload,
                "batch_size": batch_size,
                "examples": sample_count,
                "prompt_response_keys": [
                    (rows[i]["prompt_id"], rows[i]["teacher"]) for i in indices
                ],
                "total_lengths": [len(x) + len(y) for x, y in examples],
                "completion_tokens": sum(len(y) for _, y in examples),
                "task_id": os.environ.get("TASK_ID"),
                "commit": os.environ.get("TASK_COMMIT"),
                "gpu": torch.cuda.get_device_name(),
                "dtype": "bfloat16",
                "activation_checkpointing": {"backbone": False, "head": False},
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
            }
            try:
                batch_nll(model, examples[:batch_size], pad_id)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                durations = []
                means = []
                for _ in range(1):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    losses = []
                    for offset in range(0, len(examples), batch_size):
                        losses.extend(
                            batch_nll(
                                model, examples[offset : offset + batch_size], pad_id
                            )
                        )
                    torch.cuda.synchronize()
                    durations.append(time.perf_counter() - start)
                    means = [sum(loss) / len(loss) for loss in losses]
                if baseline is None:
                    baseline = means
                difference = max(
                    abs(a - b) for a, b in zip(means, baseline, strict=True)
                )
                seconds = statistics.median(durations)
                record.update(
                    status="ok",
                    seconds=seconds,
                    repetition_seconds=durations,
                    examples_per_second=sample_count / seconds,
                    completion_tokens_per_second=record["completion_tokens"] / seconds,
                    peak_allocated_GB=torch.cuda.max_memory_allocated() / 1e9,
                    max_mean_nll_difference=difference,
                    agrees_with_batch1=difference <= 0.002,
                )
            except torch.cuda.OutOfMemoryError:
                record.update(status="oom")
            measurements.append(record)
            with output.open("a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in record.items()
                        if k not in ["prompt_response_keys", "total_lengths"]
                    }
                ),
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            if record["status"] == "oom":
                break
    summary = {
        "model": target["repo"],
        "workload": cfg["workload"],
        "measurements": measurements,
        "deadline_epoch": cfg["deadline_epoch"],
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    task_output = os.environ.get("TASK_OUTPUT_DIR")
    if task_output:
        Path(task_output, "result.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
