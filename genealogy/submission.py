"""Build and validate the per-student prediction file used by the evaluation API."""

import json
from math import isfinite
from pathlib import Path

CAPABILITIES = ("reasoning", "math", "IF", "agentic")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )


def read_roster(path: Path) -> dict[str, frozenset[str]]:
    """Read student IDs and allowed teachers from GET /v1/challenge."""
    manifest = read_json(path)
    students = manifest.get("students") if isinstance(manifest, dict) else None
    if not isinstance(students, dict) or not students:
        raise ValueError("Expected a challenge manifest with student IDs")
    roster = {}
    for student, entry in students.items():
        teachers = entry.get("teachers") if isinstance(entry, dict) else None
        if not isinstance(teachers, list) or not all(
            isinstance(t, str) for t in teachers
        ):
            raise ValueError(f"Expected a teacher list for {student}")
        roster[student] = frozenset(teachers)
    return roster


def _number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(value) and value >= 0
    except OverflowError:
        return False


def validate_submission(predictions: object, roster: dict[str, frozenset[str]]) -> None:
    """Check the submission shape and IDs before sending a prediction file."""
    if not isinstance(predictions, dict) or predictions.keys() != roster.keys():
        raise ValueError("Include exactly the manifest's student IDs from both splits")
    for student, capabilities in predictions.items():
        if not isinstance(capabilities, dict) or set(capabilities) - set(CAPABILITIES):
            raise ValueError(f"{student}: use reasoning, math, IF, or agentic")
        for capability, teachers in capabilities.items():
            if not isinstance(teachers, dict) or teachers.keys() - roster[student]:
                raise ValueError(f"{student} / {capability}: use allowed teacher IDs")
            for teacher, prediction in teachers.items():
                if isinstance(prediction, dict):
                    valid = (
                        "mean" in prediction
                        and set(prediction) <= {"mean", "variance"}
                        and all(_number(value) for value in prediction.values())
                    )
                else:
                    valid = _number(prediction) and prediction <= 1
                if not valid:
                    raise ValueError(
                        f"{student} / {capability} / {teacher}: expected a probability "
                        "from 0 to 1 or an amount with a nonnegative mean and optional "
                        "nonnegative variance"
                    )
