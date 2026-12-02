"""No-teacher, majority, and token-loss k-nearest-neighbor baselines."""

from collections import Counter
from collections.abc import Sequence
from math import dist, isfinite

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .ancestry import ModelAncestry


def no_teachers(model_id: str) -> ModelAncestry:
    return ModelAncestry(model_id)


def majority(model_id: str, references: Sequence[ModelAncestry]) -> ModelAncestry:
    """Vote on whole genealogies; ties go to the first reference."""
    if not references:
        raise ValueError("need at least one labeled reference")
    predictions = [ancestry.for_model(model_id) for ancestry in references]
    counts = Counter(prediction.edges() for prediction in predictions)
    return max(predictions, key=lambda prediction: counts[prediction.edges()])


@torch.inference_mode()
def loss_features(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    max_length: int = 128,
) -> list[float]:
    """One mean next-token NLL per text; no padding, sampling, or label access."""
    if not texts or max_length < 2:
        raise ValueError("need probe texts and max_length >= 2")
    features = []
    was_training = model.training
    model.eval()
    try:
        for text in texts:
            tokens = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_length
            ).to(model.device)
            if tokens.input_ids.shape[1] < 2:
                raise ValueError("each probe must tokenize to at least two tokens")
            loss = model(**tokens, labels=tokens.input_ids, use_cache=False).loss.item()
            if not isfinite(loss):
                raise ValueError("nonfinite model loss")
            features.append(float(loss))
    finally:
        model.train(was_training)
    return features


def knn(
    model_id: str,
    features: Sequence[float],
    reference_features: Sequence[Sequence[float]],
    reference_ancestries: Sequence[ModelAncestry],
    k: int = 1,
) -> ModelAncestry:
    """Euclidean distance, uniform vote; ties favor the nearest reference."""
    if len(reference_features) != len(reference_ancestries):
        raise ValueError("each reference feature vector needs an ancestry")
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or not 1 <= k <= len(reference_features)
    ):
        raise ValueError("k must be an integer between 1 and the reference count")
    if not features or any(
        len(row) != len(features) or any(not isfinite(x) for x in row)
        for row in [features, *reference_features]
    ):
        raise ValueError("features must be finite, nonempty vectors of equal length")
    neighbors = sorted(
        range(len(reference_features)),
        key=lambda i: dist(features, reference_features[i]),
    )[:k]
    return majority(model_id, [reference_ancestries[i] for i in neighbors])
