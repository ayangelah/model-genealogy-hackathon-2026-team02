"""Find complete pinned model snapshots without downloading or changing caches."""

import json
from pathlib import Path
from typing import Iterable

MODEL_CACHE_ROOTS = (
    Path("/var/cache/genealogy-hackathon/hub"),
    Path("/home/team02/hf-cache/hub"),
)


def find_cached_snapshot(
    repo_id: str,
    revision: str,
    *,
    roots: Iterable[Path] = MODEL_CACHE_ROOTS,
) -> Path | None:
    """Prefer the provisioned system cache; reject incomplete pinned snapshots."""
    if "/" in revision or revision in ("", ".", ".."):
        raise ValueError("Expected a pinned revision, not a path")
    for root in roots:
        snapshot = (
            root / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
        )
        index = snapshot / "model.safetensors.index.json"
        if index.is_file():
            weights = set(json.loads(index.read_text())["weight_map"].values())
            if weights and all((snapshot / name).is_file() for name in weights):
                return snapshot
        elif (snapshot / "model.safetensors").is_file():
            return snapshot
    return None
