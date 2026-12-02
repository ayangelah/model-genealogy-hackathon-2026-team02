import json

import pytest

from genealogy import ModelAncestry as A


def test_shared_roots_serialization_and_rerooting():
    root = A("root")
    ancestry = A(
        "student",
        (A("teacher-a", (root,)), A("teacher-b", (root,))),
        teacher_weights=(0.25, 0.75),
        data_type="code",
    )
    assert A.from_dict(json.loads(json.dumps(ancestry.to_dict()))) == ancestry
    assert ancestry.edges() == {
        ("student", "teacher-a"),
        ("student", "teacher-b"),
        ("teacher-a", "root"),
        ("teacher-b", "root"),
    }
    assert ("target", "teacher-a") in ancestry.for_model("target").edges()
    assert ancestry.model_id == "student"


def test_teacher_order_does_not_change_genealogy():
    left, right = A("left"), A("right")
    a = A("shared", (left, right), (0.2, 0.8))
    b = A("shared", (right, left), (0.8, 0.2))
    assert A("student", (A("a", (a,)), A("b", (b,)))).edges()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: A(""),
        lambda: A("student", ("teacher",)),  # ty: ignore[invalid-argument-type]
        lambda: A("student", (A("t"), A("t"))),
        lambda: A("student", (A("t", (A("student"),)),)),
        lambda: A("s", (A("a", (A("root"),)), A("b", (A("root", (A("x"),)),)))),
        lambda: A("student", (A("t"),), (0.5,)),
        lambda: A("student", (A("t"),), (float("nan"),)),
        lambda: A("student", (A("t"),), (float("inf"),)),
        lambda: A("student", (A("a"), A("b")), (-0.1, 1.1)),
        lambda: A("student", (), (1.0,)),
        lambda: A("student", data_type=2),  # ty: ignore[invalid-argument-type]
        lambda: A.from_dict({"model_id": "s", "typo": []}),
        lambda: A.from_dict({"teachers": []}),
        lambda: A.from_dict({"model_id": "s", "teachers": {}}),
        lambda: A.from_dict(None),
    ],
)
def test_rejects_invalid_genealogies(factory):
    with pytest.raises(ValueError):
        factory()
