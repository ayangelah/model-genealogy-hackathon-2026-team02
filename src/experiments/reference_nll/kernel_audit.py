"""Profile actual CUDA kernels without changing the production scoring path."""

import argparse
import collections
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from batch_pilot import batch_nll
from score import encode, nll


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    remaining = cfg["deadline_epoch"] - time.time()
    if remaining <= 0:
        raise TimeoutError("Audit deadline expired")
    if not args.worker:
        subprocess.run(
            [sys.executable, __file__, "--config", str(args.config), "--worker"],
            timeout=remaining,
            check=True,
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
        **{
            "pretrained_model_name_or_path": ref["tokenizer"]["repo"],
            "revision": ref["tokenizer"]["revision"],
            "local_files_only": True,
        }
    )
    assert tokenizer is not None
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
    rows = [
        json.loads(line) for line in Path(ref["responses"]).read_text().splitlines()
    ]
    encoded = [encode(tokenizer, r["prompt"], r["response"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: sum(map(len, encoded[i])))
    cases = {
        "production_median": [order[len(order) // 2]],
        "production_longest": [order[-1]],
        "pilot_batch2_longest": order[-2:],
    }
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "model": target,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "task_id": os.environ.get("TASK_ID"),
        "commit": os.environ.get("TASK_COMMIT"),
        "score_source_sha256": hashlib.sha256(
            Path(__file__).with_name("score.py").read_bytes()
        ).hexdigest(),
        "attention_modules": sorted(
            {
                f"{type(m).__module__}.{type(m).__name__}"
                for m in model.modules()
                if "attention" in type(m).__name__.lower()
            }
        ),
        "configured_attention": {
            name: getattr(m.config, "_attn_implementation", None)
            for name, m in model.named_modules()
            if hasattr(m, "config")
        },
        "cases": [],
    }
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    for name, indices in cases.items():
        examples = [encoded[i] for i in indices]

        def run():
            if name.startswith("production"):
                return nll(model, *examples[0])
            return batch_nll(model, examples, pad)

        run()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            run()
            torch.cuda.synchronize()
        kernels = collections.defaultdict(lambda: {"count": 0, "total_us": 0.0})
        for event in prof.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                kernels[event.name]["count"] += 1
                kernels[event.name]["total_us"] += event.device_time_total
        operators = [
            {"name": e.key, "count": e.count, "device_us": e.device_time_total}
            for e in prof.key_averages()
            if any(s in e.key.lower() for s in ["attention", "softmax", "flex", "sdpa"])
        ]
        trace = output / f"{name}.trace.json"
        prof.export_chrome_trace(str(trace))
        with trace.open("rb") as src, gzip.open(str(trace) + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        trace.unlink()
        case = {
            "name": name,
            "inputs": [
                {
                    "prompt_id": rows[i]["prompt_id"],
                    "teacher": rows[i]["teacher"],
                    "prefix_tokens": len(encoded[i][0]),
                    "response_tokens": len(encoded[i][1]),
                }
                for i in indices
            ],
            "operators": operators,
            "cuda_kernels": sorted(
                [{"name": k, **v} for k, v in kernels.items()],
                key=lambda r: -r["total_us"],
            ),
        }
        result["cases"].append(case)
        (output / "result.json").write_text(json.dumps(result, indent=2))
        print(
            json.dumps(
                {"case": name, "kernel_types": len(kernels), "operators": operators}
            ),
            flush=True,
        )
        if not kernels:
            raise RuntimeError(
                "CUDA kernel tracing unavailable; cannot verify actual dispatch"
            )
    Path(os.environ["TASK_OUTPUT_DIR"], "result.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
