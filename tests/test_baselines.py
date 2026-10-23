from math import log

import pytest
import torch

from genealogy import ModelAncestry as A
from genealogy.baselines import knn, loss_features, majority, no_teachers


def test_no_teacher_and_majority_baselines():
    assert no_teachers("target") == A("target")
    a = A("dev-a", (A("teacher-a"),))
    b = A("dev-b", (A("teacher-b"),))
    c = A("dev-c", (A("teacher-a"),))
    assert majority("target", [b, a, c]) == A("target", a.teachers)
    assert majority("target", [b, a]) == A("target", b.teachers)


def test_knn_distances_votes_and_ties():
    labels = [A("dev-a", (A("a"),)), A("dev-b", (A("b"),)), A("dev-c", (A("b"),))]
    vectors = [[0.0, 0.0], [2.0, 2.0], [3.0, 3.0]]
    assert knn("target", [0.1, 0.1], vectors, labels) == A("target", (A("a"),))
    assert knn("target", [0.1, 0.1], vectors, labels, k=3) == A("target", (A("b"),))
    assert knn("target", [1.0, 1.0], vectors, labels, k=2) == A("target", (A("a"),))


@pytest.mark.parametrize("k", [0, -1, 2, 1.5, True])
def test_bad_k(k):
    with pytest.raises(ValueError):
        knn("target", [0.0], [[0.0]], [A("dev")], k=k)


@pytest.mark.parametrize(
    "features,references,labels",
    [
        ([], [[]], [A("dev")]),
        ([0.0], [[0.0, 1.0]], [A("dev")]),
        ([float("nan")], [[0.0]], [A("dev")]),
        ([0.0], [[float("inf")]], [A("dev")]),
        ([0.0], [[0.0]], []),
    ],
)
def test_bad_features(features, references, labels):
    with pytest.raises(ValueError):
        knn("target", features, references, labels)


def test_uniform_logits_have_log_vocab_loss(tiny_model):
    model, tokenizer = tiny_model
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    assert loss_features(model, tokenizer, ["the cat sat", "the dog"]) == pytest.approx(
        [log(5), log(5)]
    )
    assert model.training  # Function restores its caller's mode.


def test_next_token_shift_matches_manual_cross_entropy(tiny_model):
    model, tokenizer = tiny_model
    model.eval()
    tokens = tokenizer("the cat sat", return_tensors="pt")
    with torch.no_grad():
        logits = model(**tokens).logits
        expected = torch.nn.functional.cross_entropy(
            logits[0, :-1], tokens.input_ids[0, 1:]
        ).item()
    assert loss_features(model, tokenizer, ["the cat sat"]) == pytest.approx([expected])
    assert not model.training


@pytest.mark.parametrize("texts,max_length", [([], 8), (["the"], 8), (["the cat"], 1)])
def test_bad_probes(tiny_model, texts, max_length):
    model, tokenizer = tiny_model
    with pytest.raises(ValueError):
        loss_features(model, tokenizer, texts, max_length)
    assert model.training


def test_empty_majority_references():
    with pytest.raises(ValueError):
        majority("target", [])
