"""Evaluate already-frozen rankings; never selects or changes scoring inputs."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = (args.data / "rankings.frozen.json").read_bytes()
    frozen = json.loads(raw)
    freeze = json.loads((args.data / "freeze_receipt.json").read_text())
    keys = json.loads((args.data / "answer_key_receipt.json").read_text())
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == freeze["rankings_sha256"] == keys["rankings_sha256"]
    assert freeze["frozen_at_epoch"] < keys["first_key_read_epoch"]
    pair_bytes = (args.data / "pairs.jsonl").read_bytes()
    assert hashlib.sha256(pair_bytes).hexdigest() == frozen["pairs_sha256"]
    for line in pair_bytes.splitlines():
        pair = json.loads(line)
        assert (
            pair["student_model"]["revision"]
            == keys["students"][pair["student"]]["revision"]
        )
    original = json.loads((args.data / "original_rankings.json").read_text())
    students = {}
    for student, rows in frozen["rankings"].items():
        record = keys["students"][student]
        gt = record["answer_key"]["ground_truth"]
        winners = {
            domain: sorted(t for t, present in labels.items() if present > 0)
            for domain, labels in gt.items()
        }
        any_winners = sorted({t for ts in winners.values() for t in ts})
        top = [
            r["teacher"] for r in rows if r["mean_nll_drop"] == rows[0]["mean_nll_drop"]
        ]
        unique = len(top) == 1
        predicted = top[0] if unique else None
        students[student] = {
            "top_teachers": top,
            "unique_top": unique,
            "predicted_teacher": predicted,
            "top_mean_nll_drop": rows[0]["mean_nll_drop"],
            "top_two_margin": rows[0]["mean_nll_drop"] - rows[1]["mean_nll_drop"],
            "answer_key_teachers": winners,
            "any_teachers": any_winners,
            "no_teacher_control": not any_winners,
            "any_teacher_match": predicted in any_winners if unique else None,
            "math_teacher_match": predicted in winners["math"] if unique else None,
            "best_true_teacher_rank": next(
                (i + 1 for i, r in enumerate(rows) if r["teacher"] in any_winners), None
            ),
            "math_teacher_rank": next(
                (i + 1 for i, r in enumerate(rows) if r["teacher"] in winners["math"]),
                None,
            ),
            "original_top": original["rankings"][student][0],
            "answer_key_revision": record["revision"],
            "answer_key_sha256": record["sha256"],
        }
    distilled = [s for s in students.values() if not s["no_teacher_control"]]
    result = {
        "rankings_sha256": digest,
        "frozen_at_epoch": freeze["frozen_at_epoch"],
        "first_key_read_epoch": keys["first_key_read_epoch"],
        "students": students,
        "summary": {
            "students": len(students),
            "distilled_students": len(distilled),
            "any_teacher_hits": sum(s["any_teacher_match"] is True for s in distilled),
            "math_teacher_hits": sum(
                s["math_teacher_match"] is True for s in distilled
            ),
            "no_teacher_controls": len(students) - len(distilled),
            "pairs": 14400,
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
