"""Read-only CPU snapshot of paired scores; never opens answer keys."""

import hashlib
import json
import math
import sqlite3
import sys
import time
from pathlib import Path


def pair_cell(student, reference, expected):
    paired = sorted(set(student) & set(reference))
    if (set(student) | set(reference)) - set(expected):
        raise ValueError("Unexpected prompt in partial scores")
    drops = []
    for pid in paired:
        s, r = student[pid], reference[pid]
        for field in (
            "input_ids_sha256",
            "response_ids_sha256",
            "response_sha256",
            "tokenizer",
            "response_tokens",
        ):
            if s[field] != r[field]:
                raise ValueError("Partial pair disagrees on " + field)
        drop = r["nll"] - s["nll"]
        if not math.isfinite(drop):
            raise ValueError("Nonfinite partial score")
        drops.append(drop)
    return dict(
        paired=len(paired),
        expected=len(expected),
        student_scored=len(student),
        reference_scored=len(reference),
        mean_nll_drop=sum(drops) / len(drops) if drops else None,
        complete=len(paired) == len(expected),
    )


def collect(payload):
    root = payload["root"]
    configs = payload["configs"]
    scores = {}
    tasks = []
    with sqlite3.connect(
        "file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro",
        uri=True,
        timeout=5,
    ) as db:
        db.row_factory = sqlite3.Row
        records = list(db.execute("select * from tasks"))
    for record in records:
        task = dict(record)
        config = json.loads(task["config"])
        if config.get("experiment_root") != root:
            continue
        tasks.append(dict(id=task["id"], status=task["status"]))
        if task["status"] not in ("running", "succeeded") or not task["output_dir"]:
            continue
        path = Path(task["output_dir"]) / "scores.jsonl"
        if not path.exists():
            continue
        raw = path.read_bytes()
        if task["status"] == "succeeded":
            result = json.loads((path.parent / "result.json").read_text())
            if hashlib.sha256(raw).hexdigest() != result["scores_sha256"]:
                raise ValueError("Completed scores changed")
        for line in raw[: raw.rfind(b"\n") + 1].splitlines():
            row = json.loads(line)
            key = config["model_name"], row["dataset"], row["teacher"]
            cell = scores.setdefault(key, {})
            if row["prompt_id"] in cell:
                raise ValueError("Duplicate partial score")
            cell[row["prompt_id"]] = row
    students = [
        n for n, c in configs.items() if c["model"]["repo"].startswith("henryac/")
    ]
    cells = []
    for student in students:
        reference = next(
            n
            for n, c in configs.items()
            if n.startswith("ref-")
            and c["model"]["repo"] == configs[student]["tokenizer"]["repo"]
        )
        for dataset, prompts in payload["prompts"].items():
            for teacher in payload["teachers"]:
                cells.append(
                    dict(
                        student=student,
                        dataset=dataset,
                        teacher=teacher,
                        **pair_cell(
                            scores.get((student, dataset, teacher), {}),
                            scores.get((reference, dataset, teacher), {}),
                            prompts,
                        ),
                    )
                )
    return dict(time=time.time(), cells=cells, tasks=tasks, answer_keys_read=False)


if __name__ == "__main__":
    print(json.dumps(collect(json.load(sys.stdin))))
