"""Queued BF16 LoRA pilot/training and held-out scoring; no teacher API calls."""

import argparse
import importlib
import json
import math
import os
import random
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
    get_peft_model_state_dict = peft.get_peft_model_state_dict
    set_peft_model_state_dict = peft.set_peft_model_state_dict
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
    assert len(data) == 80
    assert {r["teacher"] for r in data} == {job["teacher"]}
    torch.manual_seed(job["seed"])
    random.seed(job["seed"])
    tokenizer = AutoTokenizer.from_pretrained(
        BASE["repo"], revision=BASE["revision"], local_files_only=True
    )
    scorer = legacy("score")
    prepared = {}
    for r in data:
        key = (r["teacher"], r["prompt_id"])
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

    def loss_for(key, builtin=False):
        x, y = prepared[key]
        ids = torch.tensor([x + y], device="cuda")
        if builtin:
            labels = ids.clone()
            labels[:, : len(x)] = -100
            return model(input_ids=ids, labels=labels, use_cache=False).loss
        logits = model(
            input_ids=ids, use_cache=False, logits_to_keep=len(y) + 1
        ).logits[0, -len(y) - 1 : -1]
        target = ids[0, -len(y) :]
        return sum(
            F.cross_entropy(
                logits[i : i + 32].float(), target[i : i + 32], reduction="sum"
            )
            for i in range(0, len(y), 32)
        ) / len(y)

    teacher = job["teacher"]
    keys = [(teacher, p) for p in job["splits"]["train"]]
    generator = random.Random(job["seed"])
    schedule = []
    for _ in range(job["epochs"]):
        epoch = keys.copy()
        generator.shuffle(epoch)
        schedule.extend(epoch)
    batch = job["effective_batch"]
    assert len(schedule) % batch == 0
    optimizer = torch.optim.AdamW(
        params, lr=job["learning_rate"], weight_decay=job["weight_decay"]
    )
    checkpoint = output / "checkpoint.pt"
    start_step = 0
    if job.get("resume_checkpoint"):
        state = torch.load(
            job["resume_checkpoint"], map_location="cpu", weights_only=False
        )
        assert state["teacher"] == teacher and state["schedule"] == schedule
        assert state["scientific_config_sha256"] == job["scientific_config_sha256"]
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        start_step = state["step"]
    started = time.monotonic()
    model.train()
    for step in range(start_step, len(schedule) // batch):
        policy.assert_model(model)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        tokens = 0
        for key in schedule[step * batch : (step + 1) * batch]:
            loss = policy.run_head(loss_for, key)
            total_loss += float(loss.detach()) / batch
            tokens += len(prepared[key][1])
            (loss / batch).backward()
        norm = float(torch.nn.utils.clip_grad_norm_(params, job["max_grad_norm"]))
        if not math.isfinite(total_loss) or not math.isfinite(norm):
            raise RuntimeError("Nonfinite training loss/gradient")
        optimizer.step()
        metric = dict(
            teacher=teacher,
            step=step + 1,
            total_steps=len(schedule) // batch,
            loss=total_loss,
            unclipped_grad_norm=norm,
            learning_rate=optimizer.param_groups[0]["lr"],
            response_tokens=tokens,
            elapsed_seconds=time.monotonic() - started,
        )
        append(output / "training.jsonl", metric)
        atomic(output / "progress.json", dict(stage="training", **metric))
        # Adapter-only model state: never save or copy full model weights.
        state = dict(
            adapter={
                k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()
            },
            optimizer=optimizer.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            python_rng=random.getstate(),
            schedule=schedule,
            step=step + 1,
            teacher=teacher,
            scientific_config_sha256=job["scientific_config_sha256"],
        )
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint)
        print(json.dumps(metric), flush=True)
    model.save_pretrained(output / "adapter", save_embedding_layers=False)

    atomic(
        output / "result.json",
        dict(
            stage="trained",
            teacher=teacher,
            dataset=job["dataset"],
            steps=len(schedule) // batch,
            checkpoint_sha256=digest(checkpoint.read_bytes()),
            elapsed_seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    main()
