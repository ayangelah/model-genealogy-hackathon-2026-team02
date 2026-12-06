"""CPU-only continuation: successful queued pilot -> eight queued baselines."""

import argparse
import fcntl
import json
import time
from pathlib import Path

from common import TEACHERS, append, atomic

from genealogy.task_queue import Queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    root = args.root
    lock = (root / "continuation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = Queue(Path("/home/team02/model-genealogy/task_queue.sqlite3"))
    repo = Path("/home/team02/model-genealogy")
    config = json.loads((root / "config.json").read_text())
    deadline = time.monotonic() + 72 * 3600
    while time.monotonic() < deadline:
        with queue.connect() as db:
            tasks = [
                dict(r)
                for r in db.execute("select * from tasks")
                if json.loads(r["config"]).get("experiment_root") == str(root)
            ]
        for task in tasks:
            task["job"] = json.loads(task["config"])
        superseded = {t["job"].get("supersedes_task_id") for t in tasks}
        tasks = [t for t in tasks if t["id"] not in superseded]
        pilot = [t for t in tasks if t["job"]["stage"] == "pilot"]
        training = [t for t in tasks if t["job"]["stage"] == "train"]
        failures = [t["id"] for t in tasks if t["status"] in ("failed", "cancelled")]
        if failures:
            atomic(
                root / "continuation.json",
                dict(
                    phase="held after failure", task_ids=failures, automatic_retry=False
                ),
            )
            return
        if len(pilot) != 1:
            raise RuntimeError(
                "Expected exactly one pilot; inspect authoritative queue"
            )
        if not training and pilot[0]["status"] == "succeeded":
            evidence = json.loads(
                (Path(pilot[0]["output_dir"]) / "result.json").read_text()
            )
            if not evidence.get("passed"):
                raise RuntimeError("Pilot did not pass")
            for teacher in TEACHERS:
                job = dict(
                    config,
                    stage="train",
                    teacher=teacher,
                    name="omi2-shadow-" + teacher,
                    pilot_task_id=pilot[0]["id"],
                    pilot_evidence=evidence,
                )
                task_id = queue.enqueue(
                    repo,
                    args.commit,
                    "src/experiments/omi2_single_teacher/train.py",
                    job,
                    [str(repo / ".venv/bin/python")],
                    "clayjonesthomas",
                )
                append(
                    root / "queue_receipts.jsonl",
                    dict(
                        task_id=task_id,
                        stage="train",
                        teacher=teacher,
                        name=job["name"],
                        commit=args.commit,
                    ),
                )
            atomic(
                root / "continuation.json",
                dict(
                    phase="training queued",
                    commit=args.commit,
                    pilot_task_id=pilot[0]["id"],
                    pilot_evidence=evidence,
                ),
            )
            continue
        if training and len(training) != 8:
            raise RuntimeError("Partial submission: inspect; never fill automatically")
        if len(training) == 8 and all(t["status"] == "succeeded" for t in training):
            atomic(
                root / "complete.json",
                dict(
                    tasks=[t["id"] for t in training],
                    commit=args.commit,
                    completed=time.time(),
                ),
            )
            atomic(
                root / "continuation.json", dict(phase="complete", commit=args.commit)
            )
            return
        atomic(
            root / "continuation.json",
            dict(
                phase="waiting for pilot" if not training else "training/scoring",
                commit=args.commit,
                statuses={t["job"]["name"]: t["status"] for t in tasks},
            ),
        )
        time.sleep(30)
    raise TimeoutError("Continuation exceeded 72 hours")


if __name__ == "__main__":
    main()
