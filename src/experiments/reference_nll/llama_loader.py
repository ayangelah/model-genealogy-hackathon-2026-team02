"""Load pinned weights-only Llama tensors directly from the shared cache."""

import json
from pathlib import Path


def load_weights_only(target, config, max_memory):
    import torch
    from accelerate import dispatch_model, infer_auto_device_map, init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    snapshot = (
        Path("/home/team02/hf-cache/hub")
        / ("models--" + target["repo"].replace("/", "--"))
        / "snapshots"
        / target["revision"]
    )
    snapshot = Path(target.get("snapshot_path", str(snapshot)))
    if not snapshot.is_dir():
        raise FileNotFoundError("Pinned student snapshot is absent from shared cache")
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        dtype=torch.bfloat16,
        no_split_module_classes=model._no_split_modules,
    )
    if any(str(d) in ("cpu", "disk") for d in device_map.values()):
        raise RuntimeError("Weights must fit the reserved GPUs without offloading")
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    seen = set()
    files = sorted(snapshot.glob("weights-*.safetensors"))
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected or duplicate tensor: {key}")
                if tuple(f.get_slice(key).get_shape()) != expected[key]:
                    raise ValueError(f"Tensor shape mismatch: {key}")
                matches = [m for m in device_map if m == "" or key.startswith(m + ".")]
                device = device_map[max(matches, key=len)]
                value = f.get_tensor(key)
                set_module_tensor_to_device(
                    model, key, device, value=value, dtype=torch.bfloat16
                )
                del value
                seen.add(key)
    if seen != set(expected):
        raise ValueError(f"Missing tensors: {sorted(set(expected) - seen)}")
    print(
        json.dumps(
            {
                "loaded_tensors": len(seen),
                "shards": len(files),
                "device_map": device_map,
            }
        ),
        flush=True,
    )
    return dispatch_model(model, device_map=device_map)
