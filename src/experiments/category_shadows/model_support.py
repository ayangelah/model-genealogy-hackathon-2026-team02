"""Pinned base loading and response boundaries for category shadow training."""

from experiments.omi2_single_teacher.common import BASE, legacy


def encode(job, tokenizer, prompt, response, limit):
    x, y = legacy("score").encode(tokenizer, prompt, response, limit)
    if job.get("base", BASE)["repo"] == "openai/gpt-oss-20b":
        header = "<|start|>assistant"
        suffix = tokenizer.encode(header, add_special_tokens=False)
        if x[-len(suffix) :] != suffix:
            raise ValueError("Unexpected GPT-OSS generation prefix")
        boundary = "<|channel|>final<|message|>"
        marker = "SHADOW_BOUNDARY_SENTINEL_72e6"
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": marker},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        if rendered.count(marker) != 1 or not rendered.split(marker)[0].endswith(
            header + boundary
        ):
            raise ValueError("GPT-OSS final body boundary differs from template")
        x += tokenizer.encode(boundary, add_special_tokens=False)
    return x, y


def load_model(job):
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    from genealogy.model_cache import find_cached_snapshot

    base = job.get("base", dict(BASE, multimodal=True))
    snapshot = find_cached_snapshot(base["repo"], base["revision"])
    if snapshot is None:
        raise ValueError("Pinned base is absent from the shared cache")
    count = job.get("gpu_count", 1)
    assert torch.cuda.device_count() == count
    options = {}
    if base.get("dequantize_mxfp4"):
        options["quantization_config"] = getattr(transformers, "Mxfp4Config")(
            dequantize=True
        )
    if count > 1:
        options["max_memory"] = {i: "36GiB" for i in range(count)}
    cls = (
        AutoModelForImageTextToText
        if base.get("multimodal", False)
        else AutoModelForCausalLM
    )
    if base.get("model_class"):
        cls = getattr(transformers, base["model_class"])
    model = cls.from_pretrained(
        str(snapshot),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        device_map="balanced" if count > 1 else {"": 0},
        use_kernels=False,
        **options,
    )
    assert_gpu_resident(model, count)
    return model


def attention_target(name, job):
    base = job.get("base", dict(BASE, multimodal=True))
    return name.endswith(tuple("." + t for t in job["target_modules"])) and (
        "language_model" in name if base.get("multimodal") else ".self_attn." in name
    )


def assert_gpu_resident(model, count):
    """Validate actual placement; explicit single-device loads may omit metadata."""
    placement = getattr(model, "hf_device_map", {})
    if any(str(v) in ("cpu", "disk") for v in placement.values()):
        raise ValueError("Training must remain on assigned GPUs")
    seen = False
    for parameter in model.parameters():
        seen = True
        if parameter.device.type != "cuda" or parameter.device.index not in range(
            count
        ):
            raise ValueError("Model parameters are outside assigned GPUs")
    if not seen:
        raise ValueError("Loaded model has no parameters")


def build_schedule(keys, seed, epochs, batch, target_steps=None):
    import random

    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Training keys must be nonempty and unique")
    generator = random.Random(seed)
    schedule = []
    for _ in range(epochs):
        epoch = list(keys)
        generator.shuffle(epoch)
        schedule.extend(epoch)
    if target_steps is not None:
        target = target_steps * batch
        while len(schedule) < target:
            epoch = list(keys)
            generator.shuffle(epoch)
            schedule.extend(epoch)
        schedule = schedule[:target]
    if len(schedule) % batch:
        raise ValueError("Schedule does not fill effective batches")
    return schedule
