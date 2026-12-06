"""CPU-only GSM8K training and same-dataset scoring handoff. No API generation."""

import argparse
import fcntl
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import TEACHERS
from experiments.omi2_single_teacher.common import atomic, digest, rows
from experiments.shared_dataset_shadows.common import (
    REPO,
    ROOT,
    SHARED,
    freeze,
    normalized,
)
from experiments.shared_dataset_shadows.correct_math import cycle, training_tasks
from genealogy.task_queue import Queue

RUN = ROOT / "gsm8k-80-same-dataset-v1"


def split_prompts(prompts):
    unique, seen = [], set()
    for p in sorted(prompts, key=lambda p: p["prompt_id"]):
        text = normalized(p["prompt"])
        if text not in seen:
            unique.append(p["prompt_id"])
            seen.add(text)
    random.Random(20261205).shuffle(unique)
    if len(unique) < 120:
        raise ValueError("Need 120 unique prompts for disjoint 80/20/20")
    return dict(train=unique[:80], calibration=unique[80:100], test=unique[100:120])


def run(commit):
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        template = dict(training_tasks(q)["large"]["job"])
        for k in [
            "supersedes_task_id",
            "repair_reason",
            "scientific_config_sha256",
            "pilot_task_id",
            "pilot_evidence",
        ]:
            template.pop(k, None)
        prompts = rows(SHARED / "prompts/gsm8k.jsonl")
        split = split_prompts(prompts)
        if (RUN / "splits.json").exists():
            assert json.loads((RUN / "splits.json").read_text()) == split
        atomic(RUN / "splits.json", split)
        responses = rows(SHARED / "gsm8k.jsonl")
        indexed = {(r["teacher"], r["prompt_id"]): r for r in responses}
        assert len(indexed) == len(responses)
        prompt_text = {p["prompt_id"]: p["prompt"] for p in prompts}
        for r in responses:
            assert (
                r["dataset"] == "gsm8k" and r["prompt"] == prompt_text[r["prompt_id"]]
            )
            assert digest(r["response"].encode()) == r["response_sha256"]
        freeze(
            RUN / "generation/responses.jsonl",
            [
                indexed[t, p]
                for p in split["calibration"] + split["test"]
                for t in TEACHERS
            ],
        )
        with q.connect() as db:
            priority = (
                max(
                    [0]
                    + [
                        r[0]
                        for r in db.execute(
                            "select priority from experiment_priorities"
                        )
                    ]
                )
                + 1
            )
        q.set_experiment_priority(
            str(RUN),
            priority,
            "User requested GSM8K shadows and same-dataset evaluation",
        )
        deadline = time.monotonic() + 6 * 3600
        while True:
            with q.connect() as db:
                own = [
                    dict(t)
                    for t in db.execute("select * from tasks")
                    if json.loads(t["config"]).get("experiment_root") == str(RUN)
                ]
            trained, waiting, submitted = {}, [], []
            for teacher in TEACHERS:
                found = [
                    t
                    for t in own
                    if (c := json.loads(t["config"])).get("stage") == "train"
                    and c["teacher"] == teacher
                ]
                assert len(found) <= 1
                if found:
                    t = found[0]
                    if t["status"] == "succeeded":
                        result = json.loads(
                            (Path(t["output_dir"]) / "result.json").read_text()
                        )
                        assert result["steps"] == 15 and result["dataset"] == "gsm8k"
                        t["job"] = json.loads(t["config"])
                        trained[teacher] = t
                    else:
                        waiting.append(
                            dict(teacher=teacher, id=t["id"], status=t["status"])
                        )
                    continue
                path = RUN / "inputs" / (teacher + ".jsonl")
                sha = freeze(path, [indexed[teacher, p] for p in split["train"]])
                cfg = dict(
                    template,
                    experiment_root=str(RUN),
                    dataset="gsm8k",
                    variant="gsm8k",
                    stage="train",
                    name="sharedsh-gsm8k-" + teacher,
                    teacher=teacher,
                    responses=str(path),
                    response_sha256=sha,
                    splits=split,
                    training_examples=80,
                    target_steps=15,
                    activation_checkpointing=dict(backbone=False, head=False),
                    microbatch=1,
                    effective_batch=16,
                    epochs=3,
                )
                cfg.pop("parent_experiment_root", None)
                cfg["scientific_config_sha256"] = digest(
                    json.dumps(cfg, sort_keys=True).encode()
                )
                task_id = q.enqueue(
                    REPO,
                    commit,
                    "src/experiments/category_shadows/train.py",
                    cfg,
                    [str(REPO / ".venv/bin/python")],
                    "clayjonesthomas",
                )
                receipt = dict(id=task_id, name=cfg["name"], commit=commit)
                with (RUN / "receipts.jsonl").open("a") as f:
                    f.write(json.dumps(receipt) + "\n")
                submitted.append(receipt)
            if len(trained) == 8:
                atomic(
                    RUN / "training_provenance.json",
                    {
                        k: dict(task_id=v["id"], commit=v["commit_sha"])
                        for k, v in trained.items()
                    },
                )
                if cycle(q, RUN, trained, commit, split, dataset="gsm8k"):
                    return
            else:
                status = dict(
                    complete=False,
                    stage="train",
                    trained=list(trained),
                    waiting=waiting,
                    submitted=submitted,
                )
                atomic(RUN / "status.json", status)
                print(json.dumps(status), flush=True)
            if time.monotonic() > deadline:
                raise TimeoutError("GSM8K continuation exceeded six hours")
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    run(parser.parse_args().commit)
