"""Blend sparse top-teacher math guesses into a preserved rubric, private only."""

import argparse
import copy
import fcntl
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import TEACHERS
from genealogy.models import CHALLENGE_PRIVATE_MODELS

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]
ARTIFACTS = REPO / "outputs/shared_dataset_shadows"
PRIVATE = {s.id for s in CHALLENGE_PRIVATE_MODELS}


def blend(original, guesses):
    result = copy.deepcopy(original)
    changed = []
    for student, prediction in guesses.items():
        if student not in PRIVATE:
            raise ValueError("Attempted non-private update: " + student)
        if student not in original:
            raise ValueError("Student missing from original rubric: " + student)
        before = original[student].get("math", {})
        new = prediction["math"]
        values = {}
        for teacher in TEACHERS:
            old = before.get(teacher, original[student].get(teacher, 0.0))
            target = new.get(teacher, 0.0)
            if not isinstance(old, (float, int)) or not 0 <= old <= 1:
                raise ValueError("Expected probability-valued original math cell")
            assert target in [0.0, 1.0]
            values[teacher] = 0.5 * old + 0.5 * target
        result[student]["math"] = values
        changed.append(student)
    for student in original:
        if student not in changed:
            assert result[student] == original[student]
        else:
            assert {k: v for k, v in result[student].items() if k != "math"} == {
                k: v for k, v in original[student].items() if k != "math"
            }
    return result, changed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(SOURCE.parent / "omi2_single_teacher"))
    remote = importlib.import_module("laptop").remote
    original = json.loads((ARTIFACTS / "original_final_81.74.json").read_text())
    deadline = time.monotonic() + 12 * 3600
    with (ARTIFACTS / "private_math_blend.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            data = remote(
                """import json
from pathlib import Path
root=Path('/home/team02/clay-math-base-shadows/2026-12-05-private-math-fits-v1')
data={}
for n in ["math_guesses","fits","status"]:
 p=root/(n+".json")
 data[n]=json.loads(p.read_text()) if p.exists() else {}
print(json.dumps(data))""",
                {},
            )
            result, changed = blend(original, data["math_guesses"])
            output = ARTIFACTS / "final_81.74_math_blend50.json"
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(output)
            status = dict(
                updated_private_math=len(changed),
                updated_students=changed,
                unchanged_private_students=sorted(PRIVATE - set(changed)),
                source="final_81.74.json",
                blend="0.5 original + 0.5 sparse top-teacher one-hot",
                remote_status=data["status"],
            )
            (ARTIFACTS / "private_math_blend_status.json").write_text(
                json.dumps(status, indent=2) + "\n"
            )
            (ARTIFACTS / "private_math_fits.json").write_text(
                json.dumps(data["fits"], indent=2) + "\n"
            )
            print(
                json.dumps(
                    dict(
                        updated=len(changed),
                        remaining=len(PRIVATE) - len(changed),
                        output=str(output),
                    )
                ),
                flush=True,
            )
            if (
                not args.watch
                or data["status"].get("complete")
                or time.monotonic() > deadline
            ):
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
