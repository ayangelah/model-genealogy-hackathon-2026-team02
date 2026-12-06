"""Score frozen responses through the shared queue with paired token hashes."""

import argparse
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dataset_reference_nll.common import (
    TEACHERS,
    append,
    atomic,
    digest,
    module,
    read_rows,
)


def encode(tokenizer, prompt, response, gptoss=False, limit=2048):
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if gptoss:
        if not prefix.endswith("<|start|>assistant"):
            raise ValueError("GPT-OSS template changed; boundary requires inspection")
        prefix += "<|channel|>final<|message|>"
        sentinel = "GENEALOGY_ASSISTANT_BOUNDARY_SENTINEL_91827"
        completed = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": sentinel},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        if completed.split(sentinel)[0] != prefix:
            raise ValueError("Completed GPT-OSS template disagrees with boundary")
    x = tokenizer.encode(prefix, add_special_tokens=False)
    full = tokenizer.encode(response, add_special_tokens=False)
    y = full[:limit]
    if not x or not y:
        raise ValueError("Empty prompt or response tokens")
    return x, y, len(full)


def load_policy(job):
    path = Path(job["activation_policy_file"])
    if digest(path.read_bytes()) != job["activation_policy_sha256"]:
        raise ValueError("Shared activation policy helper changed")
    spec = importlib.util.spec_from_file_location("podrun_activation_policy", path)
    assert spec and spec.loader
    helper = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    return helper.Policy.from_environment()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    os.environ["PODRUN_ACTIVATION_CHECKPOINTING"] = json.dumps(
        {"backbone": False, "head": False}
    )
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        os.environ.pop(key, None)
    import torch
    import transformers
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    assert torch.cuda.device_count() == job.get("gpu_count", 1)
    output = Path(os.environ["TASK_OUTPUT_DIR"])
    source = Path(job["responses"])
    if digest(source.read_bytes()) != job["responses_sha256"]:
        raise ValueError("Frozen responses changed")
    rows = read_rows(source)
    expected = (
        {tuple(record) for record in job["expected_records"]}
        if "expected_records" in job
        else {(job["dataset"], t, p) for t in TEACHERS for p in job["prompt_ids"]}
    )
    if (
        len(rows) != len(expected)
        or {(r["dataset"], r["teacher"], r["prompt_id"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete or duplicate teacher/prompt coverage")
    for r in rows:
        assert digest(r["response"].encode()) == r["response_sha256"]
    target = job["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        job["tokenizer"]["repo"],
        revision=job["tokenizer"]["revision"],
        local_files_only=True,
    )
    assert tokenizer is not None
    prepared = [
        encode(
            tokenizer,
            r["prompt"],
            r["response"],
            gptoss=job["tokenizer"]["repo"] == "openai/gpt-oss-20b",
        )
        for r in rows
    ]
    by_length = sorted(
        range(len(rows)), key=lambda i: len(prepared[i][0]) + len(prepared[i][1])
    )
    checks = list(dict.fromkeys([by_length[len(rows) // 2], by_length[-1]]))
    options = {}
    if target.get("dequantize_mxfp4"):
        options["quantization_config"] = getattr(transformers, "Mxfp4Config")(
            dequantize=True
        )
    if target.get("config_reference"):
        ref = target["config_reference"]
        options["config"] = AutoConfig.from_pretrained(
            ref["repo"], revision=ref["revision"], local_files_only=True
        )
    if job.get("gpu_count", 1) == 2:
        options["max_memory"] = {i: "72GiB" for i in range(2)}
    if target.get("weights_only"):
        model = module("llama_loader").load_weights_only(
            target, options["config"], options["max_memory"]
        )
    else:
        cls = (
            AutoModelForImageTextToText
            if target.get("multimodal")
            else AutoModelForCausalLM
        )
        if target.get("model_class"):
            cls = getattr(transformers, target["model_class"])
        model = cls.from_pretrained(
            target.get("snapshot_path", target["repo"]),
            revision=target["revision"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            **options,
        )
    if any(
        str(d) in ("cpu", "disk") for d in getattr(model, "hf_device_map", {}).values()
    ):
        raise RuntimeError("CPU/disk model offload is not permitted")
    if job.get("adapter"):
        for name, sha in job["adapter_hashes"].items():
            assert digest((Path(job["adapter"]) / name).read_bytes()) == sha
        sys.path.insert(0, job["dependencies_path"])
        peft = importlib.import_module("peft")
        model = peft.PeftModel.from_pretrained(
            model, job["adapter"], is_trainable=False
        )
    model.eval()
    policy = load_policy(job)
    policy.configure_model(model)
    policy.assert_model(model)
    core = module("score")
    done = read_rows(output / "scores.jsonl")
    if done:
        raise RuntimeError("Existing scores require a separate explicit resume task")
    config_sha = digest(args.config.read_bytes())
    started = time.monotonic()
    for i in checks + [i for i in by_length if i not in checks]:
        row = rows[i]
        prefix, response, full_length = prepared[i]
        before = time.monotonic()
        losses = policy.run_head(core.nll, model, prefix, response)
        value = sum(losses) / len(losses)
        if not math.isfinite(value):
            raise ValueError("Nonfinite score")
        if i in checks:
            ids = torch.tensor(
                [prefix + response], device=next(model.parameters()).device
            )
            labels = ids.clone()
            labels[:, : len(prefix)] = -100
            with torch.inference_mode():
                builtin = model(
                    input_ids=ids, labels=labels, use_cache=False
                ).loss.item()
            append(
                output / "validation.jsonl",
                dict(
                    prompt_id=row["prompt_id"],
                    teacher=row["teacher"],
                    sequence_tokens=ids.shape[1],
                    measured=value,
                    builtin=builtin,
                    absolute_error=abs(builtin - value),
                    activation_checkpointing={"backbone": False, "head": False},
                    precision="BF16",
                    batch=1,
                ),
            )
            if abs(builtin - value) > 0.002:
                raise ValueError("Completion NLL disagrees with built-in loss")
            del ids, labels
        record = dict(
            dataset=row["dataset"],
            category=row["category"],
            prompt_id=row["prompt_id"],
            teacher=row["teacher"],
            model=target,
            adapter_hashes=job.get("adapter_hashes"),
            model_name=job["model_name"],
            tokenizer=job["tokenizer"],
            response_sha256=row["response_sha256"],
            input_ids_sha256=digest(json.dumps(prefix).encode()),
            response_ids_sha256=digest(json.dumps(response).encode()),
            response_tokens=len(response),
            full_response_tokens=full_length,
            truncated=full_length > len(response),
            nll=value,
            seconds=time.monotonic() - before,
            config_sha256=config_sha,
            task_commit=os.environ["TASK_COMMIT"],
        )
        append(output / "scores.jsonl", record)
        done.append(record)
        if len(done) % 50 == 0 or len(done) == len(rows):
            atomic(
                output / "progress.json",
                dict(
                    scored=len(done),
                    expected=len(rows),
                    dataset=job["dataset"],
                    model=target["repo"],
                    elapsed=time.monotonic() - started,
                ),
            )
            print(
                json.dumps(
                    dict(scored=len(done), dataset=job["dataset"], model=target["repo"])
                ),
                flush=True,
            )
    atomic(
        output / "result.json",
        dict(
            rows=len(done),
            scores_sha256=digest((output / "scores.jsonl").read_bytes()),
            truncated=sum(r["truncated"] for r in done),
            task_commit=os.environ["TASK_COMMIT"],
            precision="BF16",
            batch=1,
            cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
            activation_checkpointing={"backbone": False, "head": False},
            torch_version=torch.__version__,
            transformers_version=transformers.__version__,
        ),
    )


if __name__ == "__main__":
    main()
