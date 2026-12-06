"""Durable CPU generation driver -> shared GPU queue -> frozen rankings -> labels."""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

from analyze import finish
from common import (
    DATABASE,
    DATASETS,
    REPO,
    RUNNER,
    append,
    atomic,
    digest,
    model_configs,
    read_rows,
)
from generate import generate

from genealogy.task_queue import Queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--github-user", required=True)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    atomic(
        root / "pipeline_state.json",
        dict(
            phase="CPU generation",
            commit=args.commit,
            pid=os.getpid(),
            started=time.time(),
            workers=args.workers,
        ),
    )
    if not generate(root, args.workers):
        return
    os.environ.pop("OPENROUTER_API_KEY", None)
    configs = model_configs()
    queue = Queue(Path(DATABASE))
    policy = root / "shared/activation_checkpointing.py"
    receipt_path = root / "queue_receipts.jsonl"
    receipts = read_rows(receipt_path)
    if receipts:
        raise RuntimeError("Queue submissions already exist; inspect before restarting")
    for dataset in DATASETS:
        responses = root / "generation" / (dataset + ".jsonl")
        prompts = read_rows(root / "probes" / (dataset + ".jsonl"))
        for name, scientific in configs.items():
            short = (
                name.replace("ref-", "")
                .replace("gemma-4-", "g")
                .replace("-it", "")
                .replace("llama-3.1-70B-instruct", "llama70")
            )
            short = short if name.startswith("ref-") else short[:8]
            stage = "r" if name.startswith("ref-") else "s"
            job = dict(
                name=f"dsref-{dataset}-{stage}-{short}"[:34],
                dataset=dataset,
                model_name=name,
                model=scientific["model"],
                tokenizer=scientific["tokenizer"],
                responses=str(responses),
                responses_sha256=digest(responses.read_bytes()),
                prompt_ids=[p["prompt_id"] for p in prompts],
                experiment_root=str(root),
                gpu_count=2 if scientific.get("gpu_memory_gib") else 1,
                activation_policy_file=str(policy),
                activation_policy_sha256=digest(policy.read_bytes()),
                activation_checkpointing={"backbone": False, "head": False},
            )
            task_id = queue.enqueue(
                REPO,
                args.commit,
                "src/experiments/dataset_reference_nll/score_dataset.py",
                job,
                [RUNNER],
                args.github_user,
            )
            receipt = dict(
                task_id=task_id,
                name=job["name"],
                dataset=dataset,
                model_name=name,
                gpu_count=job["gpu_count"],
                commit=args.commit,
            )
            append(receipt_path, receipt)
            receipts.append(receipt)
            print(json.dumps(receipt), flush=True)
    assert len(receipts) == 104
    ids = {r["task_id"] for r in receipts}
    deadline = time.monotonic() + 72 * 3600
    while time.monotonic() < deadline:
        with sqlite3.connect(
            "file:" + DATABASE + "?mode=ro", uri=True, timeout=5
        ) as db:
            db.row_factory = sqlite3.Row
            tasks = [
                dict(r) for r in db.execute("select * from tasks") if r["id"] in ids
            ]
        if len(tasks) != 104:
            raise RuntimeError("Missing submitted queue task")
        counts = {
            status: sum(t["status"] == status for t in tasks)
            for status in ("queued", "running", "succeeded", "failed")
        }
        atomic(
            root / "pipeline_state.json",
            dict(
                phase="GPU scoring",
                task_counts=counts,
                commit=args.commit,
                updated=time.time(),
                dataset_rankings_expected=72,
            ),
        )
        failures = [t["id"] for t in tasks if t["status"] == "failed"]
        if failures:
            atomic(
                root / "failure.json", dict(task_ids=failures, automatic_retries=False)
            )
            raise RuntimeError("Scoring tasks failed; inspect persisted artifacts")
        if counts["succeeded"] == 104:
            finish(root, tasks, configs)
            atomic(
                root / "pipeline_state.json",
                dict(
                    phase="complete",
                    commit=args.commit,
                    task_counts=counts,
                    updated=time.time(),
                    dataset_rankings=72,
                ),
            )
            return
        time.sleep(15)
    raise TimeoutError("Scoring monitor exceeded 72 hours; queue artifacts retained")


if __name__ == "__main__":
    main()
