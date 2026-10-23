"""Edit examples/models.json, then run: uv run python example.py"""

import argparse
import gc
import json
from pathlib import Path

from genealogy.baselines import knn, loss_features
from genealogy.loading import load_model


def run(manifest: dict, probes: list[str], *, k: int = 1, device: str = "cpu"):
    references, labels = [], []
    reference_ids = [entry["id"] for entry in manifest["references"]]
    target_ids = [entry["id"] for entry in manifest["targets"]]
    if (
        not reference_ids
        or not target_ids
        or len(set(reference_ids)) != len(reference_ids)
        or len(set(target_ids)) != len(target_ids)
        or set(reference_ids) & set(target_ids)
    ):
        raise ValueError("need distinct, nonempty reference and target model IDs")
    for entry in manifest["references"]:
        model, tokenizer = load_model(
            entry["id"], revision=entry.get("revision"), device=device
        )
        if model.ancestry is None:
            raise ValueError(f"reference {entry['id']} has no ancestry label")
        labels.append(model.ancestry)
        references.append(loss_features(model, tokenizer, probes))
        del model, tokenizer
        gc.collect()

    predictions = {}
    for entry in manifest["targets"]:
        model, tokenizer = load_model(
            entry["id"], revision=entry.get("revision"), device=device
        )
        features = loss_features(model, tokenizer, probes)
        predictions[entry["id"]] = knn(
            entry["id"], features, references, labels, k
        ).to_dict()
        del model, tokenizer
        gc.collect()
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="examples/models.json")
    parser.add_argument("--probes", default="examples/probes.txt")
    parser.add_argument("--output", default="predictions.json")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(
        json.loads(Path(args.models).read_text()),
        Path(args.probes).read_text().splitlines(),
        k=args.k,
        device=args.device,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
