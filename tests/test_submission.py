from pathlib import Path

import pytest

from genealogy.submission import read_json, read_roster, validate_submission

EXAMPLES = Path("examples")


def test_mixed_example_and_empty_cells_validate() -> None:
    roster = read_roster(EXAMPLES / "challenge.json")
    validate_submission(read_json(EXAMPLES / "submission.json"), roster)
    validate_submission({student: {} for student in roster}, roster)


@pytest.mark.parametrize(
    "prediction",
    [
        {"demo-public": {}},
        {"demo-public": {}, "demo-private": {}, "unknown": {}},
        {"demo-public": {}, "demo-private": {"if": {}}},
        {"demo-public": {}, "demo-private": {"math": {"demo-teacher-a": 0.6}}},
        {"demo-public": {}, "demo-private": {"math": {"demo-teacher-b": True}}},
        {"demo-public": {}, "demo-private": {"math": {"demo-teacher-b": 1.1}}},
        {"demo-public": {}, "demo-private": {"math": {"demo-teacher-b": float("inf")}}},
        {
            "demo-public": {},
            "demo-private": {"math": {"demo-teacher-b": {"variance": 1}}},
        },
        {
            "demo-public": {},
            "demo-private": {"math": {"demo-teacher-b": {"mean": 1, "variance": -1}}},
        },
    ],
)
def test_invalid_predictions_are_rejected(prediction: object) -> None:
    with pytest.raises(ValueError):
        validate_submission(prediction, read_roster(EXAMPLES / "challenge.json"))


def test_duplicate_json_keys_raise_an_error(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.json"
    path.write_text('{"student": {}, "student": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_json(path)
