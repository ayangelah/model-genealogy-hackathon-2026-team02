"""Explicit cross-dataset test: GSM8K shadows on frozen original OMI2 probes."""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import TEACHERS
from experiments.omi2_single_teacher.common import atomic, rows
from experiments.shared_dataset_shadows.common import BASELINE, REPO, ROOT, freeze
from experiments.shared_dataset_shadows.correct_math import cycle
from experiments.shared_dataset_shadows.gsm8k import RUN as TRAINING
from genealogy.task_queue import Queue

RUN = ROOT / "gsm8k-on-original-omi2-v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        trained = {}
        with q.connect() as db:
            for row in db.execute("select * from tasks where status='succeeded'"):
                t = dict(row)
                c = json.loads(t["config"])
                if (
                    c.get("experiment_root") == str(TRAINING)
                    and c.get("stage") == "train"
                ):
                    assert c["dataset"] == "gsm8k" and c["teacher"] not in trained
                    t["job"] = c
                    trained[c["teacher"]] = t
        assert set(trained) == set(TEACHERS)
        reference = json.loads((BASELINE / "evaluation/bundle.json").read_text())[
            "datasets"
        ]["omi2"]
        freeze(
            RUN / "generation/responses.jsonl",
            rows(BASELINE / "evaluation/omi2/responses.jsonl"),
        )
        atomic(RUN / "splits.json", reference["splits"])
        atomic(
            RUN / "training_provenance.json",
            {
                k: dict(task_id=v["id"], commit=v["commit_sha"])
                for k, v in trained.items()
            },
        )
        # Preserve the current math scheduling tier; do not preempt running jobs.
        with q.connect() as db:
            row = db.execute(
                "select priority from experiment_priorities where experiment_root=?",
                (str(TRAINING),),
            ).fetchone()
        q.set_experiment_priority(
            str(RUN),
            row[0] if row else 0,
            "User requested GSM8K shadows on original OMI2 responses",
        )
        deadline = time.monotonic() + 6 * 3600
        while not cycle(
            q,
            RUN,
            trained,
            args.commit,
            reference["splits"],
            dataset="omi2",
            reference=reference,
            name_prefix="gsm8k-on-omi2",
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("Cross-dataset scoring exceeded six hours")
            time.sleep(20)


if __name__ == "__main__":
    main()
