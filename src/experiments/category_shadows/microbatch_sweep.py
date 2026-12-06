"""Queued BF16 LoRA pilot/training and held-out scoring; no teacher API calls."""

import argparse
import gc
import importlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.omi2_single_teacher.common import (
    BASE,
    append,
    atomic,
    digest,
    legacy,
    load_policy,
    rows,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    sys.path.insert(0, job["dependencies_path"])
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        os.environ.pop(k, None)
    os.environ["PODRUN_ACTIVATION_CHECKPOINTING"] = json.dumps(
        job["activation_checkpointing"]
    )
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    peft = importlib.import_module("peft")
    LoraConfig = peft.LoraConfig
    get_peft_model = peft.get_peft_model
    assert peft.__version__ == job["dependencies"]["peft"]
    assert torch.cuda.device_count() == 1
    output = Path(os.environ["TASK_OUTPUT_DIR"])
    atomic(
        output / "environment.json",
        dict(
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
            gpu=torch.cuda.get_device_name(),
            commit=os.environ["TASK_COMMIT"],
            config_sha256=digest(args.config.read_bytes()),
        ),
    )
    assert digest(Path(job["responses"]).read_bytes()) == job["response_sha256"]
    data = rows(job["responses"])
    assert len(data) >= 16
    assert job["activation_checkpointing"] == {"backbone": False, "head": False}
    torch.manual_seed(job["seed"])
    random.seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(
        BASE["repo"], revision=BASE["revision"], local_files_only=True
    )
    assert tokenizer is not None
    scorer = legacy("score")
    prepared = {}
    for r in data:
        key = (r["dataset"], r["teacher"], r["prompt_id"])
        x, y = scorer.encode(
            tokenizer, r["prompt"], r["response"], job["response_limit"]
        )
        assert digest(r["response"].encode()) == r["response_sha256"]
        assert key not in prepared
        prepared[key] = (x, y)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE["repo"],
        revision=BASE["revision"],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    targets = [
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and n.endswith(tuple("." + t for t in job["target_modules"]))
        and "language_model" in n
    ]
    if not targets:
        raise RuntimeError("No text attention projection targets found")
    model = get_peft_model(
        model,
        LoraConfig(
            r=job["rank"],
            lora_alpha=job["alpha"],
            lora_dropout=job["dropout"],
            target_modules=targets,
            bias="none",
        ),
    )
    policy = load_policy(job)
    policy.configure_model(model)
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    atomic(
        output / "adapter_config_effective.json",
        dict(
            targets=targets,
            trainable_parameters=sum(p.numel() for p in params),
            activation_checkpointing=job["activation_checkpointing"],
        ),
    )

    model.train()
    ordered = sorted(prepared, key=lambda k: sum(map(len, prepared[k])))
    middle = len(ordered) // 2
    workloads = {
        "representative": ordered[middle - 8 : middle + 8],
        "longest": ordered[-16:],
    }
    results = []
    started = time.monotonic()
    # Allocate AdamW moment storage to include persistent optimizer memory.
    moments = [torch.zeros_like(p) for p in params for _ in range(2)]
    assert moments

    def batch_loss(keys):
        pairs = [prepared[k] for k in keys]
        length = max(len(x) + len(y) for x, y in pairs)
        ids = torch.full(
            (len(keys), length),
            tokenizer.pad_token_id or 0,
            device="cuda",
            dtype=torch.long,
        )
        mask = torch.zeros_like(ids)
        for i, (x, y) in enumerate(pairs):
            ids[i, : len(x) + len(y)] = torch.tensor(x + y, device="cuda")
            mask[i, : len(x) + len(y)] = 1
        keep = length - min(len(x) for x, y in pairs) + 1
        logits = model(
            input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep
        ).logits
        offset = length - logits.shape[1]
        total = torch.zeros((), device="cuda")
        for i, (x, y) in enumerate(pairs):
            prediction = logits[i, len(x) - 1 - offset : len(x) + len(y) - 1 - offset]
            target = ids[i, len(x) : len(x) + len(y)]
            total = total + sum(
                F.cross_entropy(
                    prediction[j : j + 32].float(), target[j : j + 32], reduction="sum"
                )
                for j in range(0, len(y), 32)
            ) / len(y)
        return total / 16

    # Warm up kernels before timed comparisons. No optimizer updates.
    batch_loss(workloads["representative"][:1]).backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    for workload, keys in workloads.items():
        baseline = None
        for microbatch in [1, 2, 4, 8, 16]:
            if time.monotonic() - started > 185:
                break
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            policy.assert_model(model)
            before = time.monotonic()
            try:
                value = 0.0
                for i in range(0, 16, microbatch):
                    loss = batch_loss(keys[i : i + microbatch])
                    value += float(loss.detach())
                    loss.backward()
                    del loss
                torch.cuda.synchronize()
                seconds = time.monotonic() - before
                gradient = torch.cat(
                    [
                        p.grad.detach().flatten().cpu()
                        for p in params
                        if p.grad is not None
                    ]
                )
                if baseline is None:
                    baseline = (value, gradient)
                relative = float(
                    torch.linalg.vector_norm(gradient - baseline[1])
                    / torch.linalg.vector_norm(baseline[1]).clamp_min(1e-12)
                )
                passed = (
                    math.isfinite(value)
                    and abs(value - baseline[0]) < 0.002
                    and relative < 0.03
                )
                row = dict(
                    workload=workload,
                    microbatch=microbatch,
                    effective_batch=16,
                    seconds=seconds,
                    examples_per_second=16 / seconds,
                    supervised_tokens_per_second=sum(len(prepared[k][1]) for k in keys)
                    / seconds,
                    peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                    loss=value,
                    gradient_relative_l2=relative,
                    agreement_passed=passed,
                    status="ok",
                )
                del gradient
            except torch.OutOfMemoryError:
                if "loss" in locals():
                    del loss
                row = dict(
                    workload=workload,
                    microbatch=microbatch,
                    status="oom",
                    seconds=time.monotonic() - before,
                    peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            results.append(row)
            append(output / "sweep.jsonl", row)
            atomic(
                output / "result.json",
                dict(
                    stage="sweep",
                    complete=False,
                    results=results,
                    activation_checkpointing=job["activation_checkpointing"],
                ),
            )
            if row["status"] == "oom":
                break
    atomic(
        output / "result.json",
        dict(
            stage="sweep",
            complete=True,
            results=results,
            activation_checkpointing=job["activation_checkpointing"],
        ),
    )


def bounded():
    started = time.monotonic()
    try:
        result = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker"], timeout=235
        )
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124
    atomic(
        Path(os.environ["TASK_OUTPUT_DIR"]) / "runtime.json",
        dict(seconds=time.monotonic() - started, limit_seconds=235, returncode=code),
    )
    raise SystemExit(code)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.argv.remove("--worker")
        main()
    else:
        bounded()
