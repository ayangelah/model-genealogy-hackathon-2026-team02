"""Queued BF16 LoRA category shadows; no teacher API calls."""

import argparse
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
    load_policy,
    rows,
)


from experiments.category_shadows.model_support import encode, load_model, attention_target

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
    from transformers import AutoTokenizer

    peft = importlib.import_module("peft")
    LoraConfig = peft.LoraConfig
    get_peft_model = peft.get_peft_model
    assert peft.__version__ == job["dependencies"]["peft"]
    assert torch.cuda.device_count() == job.get("gpu_count", 1)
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
    torch.manual_seed(job["seed"])
    random.seed(job["seed"])
    base = job.get("base", BASE)
    tokenizer = AutoTokenizer.from_pretrained(
        base["repo"], revision=base["revision"], local_files_only=True
    )
    prepared = {}
    for r in data:
        key = (r["teacher"], r["prompt_id"])
        x, y = encode(
            job, tokenizer, r["prompt"], r["response"], job["response_limit"]
        )
        assert digest(r["response"].encode()) == r["response_sha256"]
        assert key not in prepared
        prepared[key] = (x, y)
    model = load_model(job)
    targets = [
        n
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and attention_target(n, job)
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

    def loss_for(key, builtin=False):
        x, y = prepared[key]
        ids = torch.tensor([x + y], device=model.get_input_embeddings().weight.device)
        if builtin:
            labels = ids.clone()
            labels[:, : len(x)] = -100
            return model(input_ids=ids, labels=labels, use_cache=False).loss
        logits = model(
            input_ids=ids, use_cache=False, logits_to_keep=len(y) + 1
        ).logits[0, -len(y) - 1 : -1]
        target = ids[0, -len(y) :].to(logits.device)
        return sum(
            F.cross_entropy(
                logits[i : i + 32].float(), target[i : i + 32], reduction="sum"
            )
            for i in range(0, len(y), 32)
        ) / len(y)

    ordered = sorted(prepared, key=lambda k: sum(map(len, prepared[k])))
    atomic(
        output / "lengths.json",
        dict(
            records=len(ordered),
            median=sum(map(len, prepared[ordered[len(ordered) // 2]])),
            longest=sum(map(len, prepared[ordered[-1]])),
        ),
    )
    # Include persistent AdamW moment storage in feasibility measurements.
    correctness_only = job.get("correctness_only", False)
    moments = [] if correctness_only else [torch.zeros_like(p) for p in params for _ in range(2)]
    checks = [ordered[len(ordered) // 2]]
    if not correctness_only:
        checks = list(dict.fromkeys(checks + [ordered[-1]]))
    if job["stage"] == "pilot":
        # No optimizer updates: compare custom completion loss/gradient to native loss.
        model.train()
        for key in checks:
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            loss = loss_for(key)
            loss.backward()
            custom = torch.cat(
                [p.grad.detach().flatten().cpu() for p in params if p.grad is not None]
            )
            model.zero_grad(set_to_none=True)
            builtin = loss_for(key, builtin=True)
            builtin.backward()
            native = torch.cat(
                [p.grad.detach().flatten().cpu() for p in params if p.grad is not None]
            )
            rel = float(
                torch.linalg.vector_norm(custom - native)
                / torch.linalg.vector_norm(native).clamp_min(1e-12)
            )
            torch.cuda.synchronize()
            append(
                output / "validation.jsonl",
                dict(
                    stage="gradient_agreement",
                    teacher=key[0],
                    prompt_id=key[1],
                    loss=float(loss.detach()),
                    builtin=float(builtin.detach()),
                    gradient_relative_l2=rel,
                    seconds=time.monotonic() - start,
                    peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                ),
            )
            if (
                not math.isfinite(rel)
                or not math.isfinite(float(loss.detach()))
                or not math.isfinite(float(builtin.detach()))
                or rel > 0.03
                or abs(float(loss.detach()) - float(builtin.detach())) > 0.002
            ):
                raise RuntimeError("Native/custom gradient agreement failed")
            del custom, native, loss, builtin
        if correctness_only:
            atomic(output / "result.json", dict(
                stage="pilot", passed=True, scope="loss_gradient_correctness_only",
                examples_checked=len(checks),
                activation_checkpointing=job["activation_checkpointing"],
                memory_stress_test=False,
            ))
            return
        workloads = {
            "representative": ordered[max(0, len(ordered)//2-job["effective_batch"]//2):][:job["effective_batch"]],
            "longest": ordered[-job["effective_batch"]:],
        }
        benchmarks = {}
        for workload, keys in workloads.items():
            model.zero_grad(set_to_none=True)
            for device in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start = time.monotonic()
            for key in keys:
                (loss_for(key) / job["effective_batch"]).backward()
            norm = float(torch.nn.utils.clip_grad_norm_(params, job["max_grad_norm"]))
            assert math.isfinite(norm) and norm > 0
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
            benchmarks[workload] = dict(
                seconds=time.monotonic()-start,
                peak_memory_gib=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())],
                unclipped_grad_norm=norm,
            )
            atomic(output / "benchmark.json", benchmarks)
        atomic(output / "result.json", dict(
            stage="pilot", passed=True, effective_batch=job["effective_batch"],
            longest_batch_seconds=benchmarks["longest"]["seconds"],
            benchmarks=benchmarks,
            activation_checkpointing=job["activation_checkpointing"],
        ))
        return


def bounded():
    """Bound pilot runtime including imports and model loading."""
    config_path = Path(sys.argv[sys.argv.index("--config") + 1])
    limit = json.loads(config_path.read_text()).get("runtime_limit_seconds", 110)
    started = time.monotonic()
    output = Path(os.environ["TASK_OUTPUT_DIR"])
    try:
        result = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker"], timeout=limit
        )
        code = result.returncode
    except subprocess.TimeoutExpired:
        code = 124
    atomic(
        output / "runtime.json",
        dict(seconds=time.monotonic() - started, limit_seconds=limit, returncode=code),
    )
    raise SystemExit(code)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.argv.remove("--worker")
        main()
    else:
        bounded()
