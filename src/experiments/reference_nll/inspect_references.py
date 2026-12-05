"""Blind weight fingerprinting; reads only configs, indexes and tensor bytes."""

import json
import os
import struct
from functools import lru_cache
from pathlib import Path

os.environ["HF_HOME"] = "/home/team02/hf-cache"
for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"]:
    os.environ.pop(key, None)
import numpy as np  # noqa: E402
import requests  # noqa: E402
from huggingface_hub import HfApi, get_token  # noqa: E402
from safetensors import safe_open  # noqa: E402

CACHE = Path("/home/team02/hf-cache/hub")
SESSION = requests.Session()
token = get_token()
if token:
    SESSION.headers["Authorization"] = "Bearer " + token


def read(repo, rev, filename, start=None, end=None):
    p = CACHE / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / filename
    if p.exists():
        with p.open("rb") as f:
            f.seek(start or 0)
            return f.read() if end is None else f.read(end - (start or 0) + 1)
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    r = SESSION.get(
        f"https://huggingface.co/{repo}/resolve/{rev}/{filename}",
        headers=headers,
        timeout=120,
    )
    r.raise_for_status()
    if start is not None and r.status_code != 206:
        raise RuntimeError("Server ignored byte range")
    return r.content


def index(repo, rev):
    p = CACHE / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    for fn in ["model.safetensors.index.json", "consolidated.safetensors.index.json"]:
        try:
            return json.loads(read(repo, rev, fn))["weight_map"]
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 404:
                raise
    result = {}
    if not list(p.glob("*.safetensors")):
        fn = "model.safetensors"
        b = read(repo, rev, fn, 0, 7)
        n = struct.unpack("<Q", b)[0]
        h = json.loads(read(repo, rev, fn, 8, 7 + n))
        return {k: fn for k in h if k != "__metadata__"}
    for f in p.glob("*.safetensors"):
        with safe_open(str(f), framework="pt") as sf:
            result.update({k: f.name for k in sf.keys()})
    if not result:
        raise RuntimeError("No tensor index")
    return result


@lru_cache(maxsize=None)
def sample(repo, rev, fn, key):
    b = read(repo, rev, fn, 0, 7)
    n = struct.unpack("<Q", b)[0]
    h = json.loads(read(repo, rev, fn, 8, 7 + n))[key]
    dt = h["dtype"]
    width = {"BF16": 2, "F16": 2, "F32": 4}[dt]
    size = int(np.prod(h["shape"]))
    chunks = []
    for pos in sorted(set([0, max(0, size // 2 - 128), max(0, size - 256)])):
        off = 8 + n + h["data_offsets"][0] + pos * width
        raw = read(repo, rev, fn, off, off + min(256, size - pos) * width - 1)
        if dt == "BF16":
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            a = np.frombuffer(raw, np.float16 if dt == "F16" else np.float32).astype(
                np.float32
            )
        chunks.append(a)
    return h["shape"], np.concatenate(chunks)


def canonical(k):
    for prefix in [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "language_model.",
    ]:
        if k.startswith(prefix):
            return k[len(prefix) :]
    return k


def main():
    import sys

    sys.path.insert(0, "/home/team02/model-genealogy/src")
    from genealogy.models import PUBLIC_MODELS

    refs = [
        "google/gemma-4-31B",
        "google/gemma-4-31B-it",
        "google/gemma-4-12B",
        "google/gemma-4-12B-it",
        "openai/gpt-oss-20b",
        "meta-llama/Llama-3.1-70B",
        "meta-llama/Llama-3.1-70B-Instruct",
        "meta-llama/Llama-3.3-70B-Instruct",
    ]
    api = HfApi()
    reference = {}
    for repo in refs:
        try:
            rev = api.model_info(repo).sha
            ix = index(repo, rev)
            reference[repo] = (rev, {canonical(k): (k, v) for k, v in ix.items()})
        except Exception as e:
            print(json.dumps({"reference_error": repo, "error": str(e)}), flush=True)
    for student in PUBLIC_MODELS:
        ix = index(student.repo_id, student.revision)
        normalized = {canonical(k): (k, v) for k, v in ix.items()}
        names = [
            k
            for k in normalized
            if k == "embed_tokens.weight"
            or any(
                k == f"layers.{i}.{suffix}"
                for i in [0, 10, 23, 40, 59, 79]
                for suffix in [
                    "input_layernorm.weight",
                    "self_attn.q_proj.weight",
                    "mlp.down_proj.weight",
                ]
            )
        ]
        values = {
            k: sample(
                student.repo_id, student.revision, normalized[k][1], normalized[k][0]
            )
            for k in names
        }
        for repo, (rev, mapping) in reference.items():
            if "embed_tokens.weight" not in mapping:
                continue
            key, fn = mapping["embed_tokens.weight"]
            try:
                shape, _ = sample(repo, rev, fn, key)
                if shape != values["embed_tokens.weight"][0]:
                    continue
                rows = []
                for k, (shape, a) in values.items():
                    if k not in mapping:
                        continue
                    key, fn = mapping[k]
                    rshape, b = sample(repo, rev, fn, key)
                    if rshape != shape:
                        continue
                    rows.append(
                        {
                            "tensor": k,
                            "n": len(a),
                            "relative_l2": float(
                                np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-20)
                            ),
                            "exact_fraction": float(np.mean(a == b)),
                        }
                    )
                print(
                    json.dumps(
                        {
                            "student": student.id,
                            "student_revision": student.revision,
                            "reference": repo,
                            "reference_revision": rev,
                            "tensors": rows,
                        }
                    ),
                    flush=True,
                )
            except Exception as e:
                print(
                    json.dumps(
                        {"student": student.id, "reference": repo, "error": str(e)}
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
