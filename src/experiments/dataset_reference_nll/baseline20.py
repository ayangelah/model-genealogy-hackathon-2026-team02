"""Freeze a shared 20-prompt subset and queue thirteen prioritized model scorers."""

import argparse
import shutil
import sqlite3
import time
from pathlib import Path

from analyze import finish
from common import (
    DATABASE,
    DATASETS,
    REPO,
    RUNNER,
    TEACHERS,
    append,
    atomic,
    digest,
    model_configs,
    read_rows,
)
from stream_scoring import growing_rows

from genealogy.task_queue import Queue


def select(source):
    rows = growing_rows(source / "generation/responses.jsonl")
    indexed = {(r["dataset"], r["teacher"], r["prompt_id"]): r for r in rows}
    selected = {}
    for dataset in DATASETS:
        probes = read_rows(source / "probes" / (dataset + ".jsonl"))
        available = [
            p
            for p in probes
            if all((dataset, t, p["prompt_id"]) in indexed for t in TEACHERS)
        ]
        if len(available) < 20:
            raise RuntimeError(f"{dataset}: only {len(available)} common prompts")
        selected[dataset] = sorted(available, key=lambda p: p["prompt_id"])[:20]
    return selected, indexed


def run(source, root, commit):
    selected, indexed = select(source)
    root.mkdir(exist_ok=False)
    (root / "probes").mkdir()
    (root / "generation").mkdir()
    shutil.copytree(source / "answer_keys", root / "answer_keys")
    shutil.copytree(source / "shared", root / "shared")
    responses = root / "generation/responses.jsonl"
    rows = []
    for dataset, probes in selected.items():
        for probe in probes:
            append(root / "probes" / (dataset + ".jsonl"), probe)
            for teacher in TEACHERS:
                row = indexed[dataset, teacher, probe["prompt_id"]]
                rows.append(row)
                append(responses, row)
    assert len(rows) == 1280
    atomic(
        root / "selection.json",
        dict(
            source=str(source),
            prompts_per_dataset=20,
            selection=(
                "First 20 prompt IDs complete for all teachers; "
                "availability-biased subset"
            ),
            prompts={d: [p["prompt_id"] for p in ps] for d, ps in selected.items()},
            responses_sha256=digest(responses.read_bytes()),
            generation_reused=True,
        ),
    )
    atomic(
        root / "generation_complete.json", dict(responses=1280, prompts_per_dataset=20)
    )
    configs = model_configs()
    queue = Queue(Path(DATABASE))
    with queue.connect() as db:
        priority = db.execute(
            "select coalesce(max(priority),0)+1 from experiment_priorities"
        ).fetchone()[0]
    queue.set_experiment_priority(
        str(root),
        priority,
        "User requested 20-point baseline prioritized over other tasks",
    )
    policy = root / "shared/activation_checkpointing.py"
    ids = set()
    for name, config in configs.items():
        short = (
            name.replace("ref-", "r-")
            .replace("gemma-4-", "g")
            .replace("-it", "")
            .replace("llama-3.1-70B-instruct", "llama70")
            if name.startswith("ref-")
            else name[:8]
        )
        job = dict(
            name="dsref20-" + short,
            experiment_root=str(root),
            dataset="baseline20",
            model_name=name,
            model=config["model"],
            tokenizer=config["tokenizer"],
            responses=str(responses),
            responses_sha256=digest(responses.read_bytes()),
            expected_records=[
                [r["dataset"], r["teacher"], r["prompt_id"]] for r in rows
            ],
            groups=[[d, t] for d in DATASETS for t in TEACHERS],
            gpu_count=2 if config.get("gpu_memory_gib") else 1,
            activation_policy_file=str(policy),
            activation_policy_sha256=digest(policy.read_bytes()),
            activation_checkpointing=dict(backbone=False, head=False),
        )
        task_id = queue.enqueue(
            REPO,
            commit,
            "src/experiments/dataset_reference_nll/score_dataset.py",
            job,
            [RUNNER],
            "clayjonesthomas",
        )
        ids.add(task_id)
        append(
            root / "queue_receipts.jsonl",
            dict(task_id=task_id, name=job["name"], model_name=name, priority=priority),
        )
    while True:
        with sqlite3.connect("file:" + DATABASE + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            tasks = [
                dict(t) for t in db.execute("select * from tasks") if t["id"] in ids
            ]
        counts = {
            s: sum(t["status"] == s for t in tasks)
            for s in ["queued", "running", "succeeded", "failed"]
        }
        atomic(
            root / "pipeline_state.json",
            dict(
                phase="20-point GPU baseline", task_counts=counts, updated=time.time()
            ),
        )
        if counts["succeeded"] == 13:
            finish(root, tasks, configs)
            return
        if counts["failed"] and not counts["queued"] and not counts["running"]:
            atomic(
                root / "failure.json",
                dict(tasks=[t["id"] for t in tasks if t["status"] == "failed"]),
            )
            return
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    run(args.source, args.root, args.commit)
