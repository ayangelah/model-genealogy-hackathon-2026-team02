import json
import subprocess
import sys

import pytest

from genealogy import ModelAncestry as A
from genealogy.scoring import edge_f1, score


def test_hand_calculated_partial_score_and_macro_average():
    answer = A("s", (A("a", (A("root"),)), A("b")))
    prediction = A("s", (A("a", (A("wrong"),)),))
    assert edge_f1(prediction, answer) == pytest.approx(2 / 5)
    assert score(
        {"s": prediction, "base": A("base")}, {"s": answer, "base": A("base")}
    ) == {
        "edge_f1": 0.7,
        "exact_match": 0.5,
    }


def test_empty_disjoint_order_and_metadata():
    assert edge_f1(A("s"), A("s")) == 1
    assert edge_f1(A("s"), A("s", (A("a"),))) == 0
    assert edge_f1(A("s", (A("a"),)), A("s", (A("b"),))) == 0
    assert (
        edge_f1(
            A("s", (A("a"), A("b")), (0.25, 0.75), "code"),
            A("s", (A("b"), A("a"))),
        )
        == 1
    )


def test_shared_edges_are_counted_once():
    shared = A("shared", (A("root"),))
    answer = A("s", (A("a", (shared,)), A("b", (shared,))))
    prediction = A("s", (A("a", (shared,)),))
    assert len(answer.edges()) == 5
    assert edge_f1(prediction, answer) == 6 / 8


@pytest.mark.parametrize(
    "predictions,answers",
    [
        ({}, {}),
        ({}, {"s": A("s")}),
        ({"s": A("s"), "extra": A("extra")}, {"s": A("s")}),
        ({"s": A("wrong")}, {"s": A("s")}),
        ({"s": A("s")}, {"s": A("wrong")}),
    ],
)
def test_submission_ids_must_match(predictions, answers):
    with pytest.raises(ValueError):
        score(predictions, answers)


def test_scoring_cli(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"s": A("s").to_dict()}))
    result = subprocess.run(
        [sys.executable, "-m", "genealogy.scoring", str(path), str(path)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == {"edge_f1": 1, "exact_match": 1}
