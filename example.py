"""Make or validate a submission template, or run a local token-loss baseline."""

import argparse
import gc
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from genealogy.ancestry import AncestryJSON, ModelAncestry
from genealogy.submission import read_json, read_roster, validate_submission


class ModelEntry(TypedDict):
    id: str
    revision: NotRequired[str]


class ModelManifest(TypedDict):
    references: list[ModelEntry]
    targets: list[ModelEntry]


def run(
    manifest: ModelManifest, probes: list[str], *, k: int = 1, device: str = "cpu"
) -> dict[str, AncestryJSON]:
    """Use labeled reference checkpoints to predict local ancestry trees."""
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
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or not 1 <= k <= len(reference_ids)
    ):
        raise ValueError("k must be an integer between 1 and the reference count")

    from genealogy.baselines import knn, loss_features
    from genealogy.loading import load_model

    references: list[list[float]] = []
    labels: list[ModelAncestry] = []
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


def read_models(path: Path) -> ModelManifest:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("expected a model manifest with references and targets")
    manifest: ModelManifest = {"references": [], "targets": []}
    for group in ("references", "targets"):
        entries = value.get(group)
        if not isinstance(entries, list):
            raise ValueError(f"{group} must be a list of model entries")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise ValueError(f"{group} entries require a model ID")
            model: ModelEntry = {"id": entry["id"]}
            if (revision := entry.get("revision")) is not None:
                if not isinstance(revision, str):
                    raise ValueError("revision must be a commit string")
                model["revision"] = revision
            manifest[group].append(model)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--challenge", type=Path, default=Path("examples/challenge.json")
    )
    source.add_argument("--models", type=Path, help="run the local token-loss baseline")
    parser.add_argument(
        "--validate", type=Path, help="check an existing submission file"
    )
    parser.add_argument("--probes", type=Path, default=Path("examples/probes.txt"))
    parser.add_argument("--output", type=Path, default=Path("predictions.json"))
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        if args.models is not None:
            if args.validate is not None:
                parser.error(
                    "--validate uses a challenge manifest, not a model manifest"
                )
            predictions = run(
                read_models(args.models),
                args.probes.read_text(encoding="utf-8").splitlines(),
                k=args.k,
                device=args.device,
            )
        else:
            roster = read_roster(args.challenge)
            if args.validate is not None:
                validate_submission(read_json(args.validate), roster)
                print(f"Valid submission: {args.validate}")
                return
            predictions = {student: {} for student in roster}
        args.output.write_text(
            json.dumps(predictions, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
