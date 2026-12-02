"""Local edge diagnostics for labeled development ancestry trees."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from .ancestry import ModelAncestry


def edge_f1(prediction: ModelAncestry, answer: ModelAncestry) -> float:
    """F1 over all ancestry edges; two empty edge sets score 1."""
    if prediction.model_id != answer.model_id:
        raise ValueError("prediction and answer must describe the same model")
    predicted, actual = prediction.edges(), answer.edges()
    total = len(predicted) + len(actual)
    return 2 * len(predicted & actual) / total if total else 1.0


def score(
    predictions: Mapping[str, ModelAncestry], answers: Mapping[str, ModelAncestry]
) -> dict[str, float]:
    """Macro-average: every evaluation model has equal weight. Require all IDs."""
    if not answers or predictions.keys() != answers.keys():
        raise ValueError("predictions must contain exactly the nonempty answer IDs")
    for model_id in answers:
        if any(
            table[model_id].model_id != model_id for table in (predictions, answers)
        ):
            raise ValueError("mapping keys must match ancestry model_id values")
    return {
        "edge_f1": sum(edge_f1(predictions[k], answers[k]) for k in answers)
        / len(answers),
        "exact_match": sum(
            predictions[k].edges() == answers[k].edges() for k in answers
        )
        / len(answers),
    }


def read_ancestries(path: str | Path) -> dict[str, ModelAncestry]:
    return {
        model_id: ModelAncestry.from_dict(value)
        for model_id, value in json.loads(Path(path).read_text()).items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("answers")
    args = parser.parse_args()
    print(
        json.dumps(
            score(read_ancestries(args.predictions), read_ancestries(args.answers))
        )
    )


if __name__ == "__main__":
    main()
