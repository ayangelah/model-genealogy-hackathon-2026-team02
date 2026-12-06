"""Score immutable completed teacher/dataset groups while CPU generation continues."""

import argparse
import fcntl
import json
import os
import sqlite3
import time
from collections import defaultdict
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

from genealogy.task_queue import Queue


def completed_groups(rows, prompts):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["dataset"], row["teacher"], row["prompt_id"]
        if key in seen:
            raise ValueError("Duplicate generation")
        seen.add(key)
        if row["dataset"] not in prompts or row["teacher"] not in TEACHERS:
            raise ValueError("Unexpected generation identity")
        if row["prompt_id"] not in prompts[row["dataset"]]:
            raise ValueError("Unexpected generated prompt")
        groups[key[:2]].append(row)
    return {
        group: sorted(items, key=lambda r: r["prompt_id"])
        for group, items in groups.items()
        if {r["prompt_id"] for r in items} == prompts[group[0]]
    }


def growing_rows(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    # The writer fsyncs whole JSONL records; ignore an in-progress final record.
    return [json.loads(line) for line in raw[: raw.rfind(b"\n") + 1].splitlines()]


def snapshot_tasks(root):
    with sqlite3.connect("file:" + DATABASE + "?mode=ro", uri=True, timeout=5) as db:
        db.row_factory = sqlite3.Row
        found = []
        for row in db.execute("select * from tasks"):
            task = dict(row)
            config = json.loads(task["config"])
            if config.get("experiment_root") == str(root):
                if not config.get("streaming"):
                    raise RuntimeError(
                        "Legacy scoring already submitted; inspect overlap"
                    )
                task["parsed_config"] = config
                found.append(task)
        return found


def run(root, commit, github_user):
    configs = model_configs()
    assert len(configs) == 13
    prompts = {
        d: {r["prompt_id"] for r in read_rows(root / "probes" / (d + ".jsonl"))}
        for d in DATASETS
    }
    assert all(len(ids) == 200 for ids in prompts.values())
    policy = root / "shared/activation_checkpointing.py"
    queue = Queue(Path(DATABASE))
    inputs = root / "stream_inputs"
    inputs.mkdir(exist_ok=True)
    receipts = root / "queue_receipts.jsonl"
    atomic(
        root / "streaming_handoff.json",
        dict(
            commit=commit,
            pid=os.getpid(),
            started=time.time(),
            method="Freeze complete 200-response teacher/dataset groups",
            legacy_tail=(
                "Original generator finishes its requests; its all-at-once "
                "submission then refuses because queue_receipts.jsonl already "
                "exists. This is an intentional handoff."
            ),
        ),
    )
    deadline = time.monotonic() + 72 * 3600
    while time.monotonic() < deadline:
        tasks = snapshot_tasks(root)
        failures = [t["id"] for t in tasks if t["status"] == "failed"]
        if failures:
            atomic(
                root / "failure.json", dict(task_ids=failures, automatic_retries=False)
            )
            # Failed groups remain claimed for inspection. Other groups and models
            # continue; incomplete coverage prevents final ranking publication.
        available = completed_groups(
            growing_rows(root / "generation/responses.jsonl"), prompts
        )
        receipt_ids = {r["task_id"] for r in read_rows(receipts)}
        # Repair a receipt interrupted after SQLite committed an enqueue.
        for task in tasks:
            if task["id"] not in receipt_ids:
                cfg = task["parsed_config"]
                append(
                    receipts,
                    dict(
                        task_id=task["id"],
                        name=cfg["name"],
                        model_name=cfg["model_name"],
                        groups=cfg["groups"],
                        commit=task["commit_sha"],
                    ),
                )
        for name, config in configs.items():
            own = [t for t in tasks if t["parsed_config"]["model_name"] == name]
            if any(t["status"] in ("queued", "running") for t in own):
                continue
            claimed = {
                tuple(group) for t in own for group in t["parsed_config"]["groups"]
            }
            ready = sorted(set(available) - claimed)
            if not ready:
                continue
            rows = [r for group in ready for r in available[group]]
            data = "".join(json.dumps(r) + "\n" for r in rows).encode()
            sha = digest(data)
            path = inputs / (sha + ".jsonl")
            if path.exists():
                assert digest(path.read_bytes()) == sha
            else:
                with path.open("xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
            short = (
                name.replace("ref-", "r-")
                .replace("gemma-4-", "g")
                .replace("-it", "")
                .replace("llama-3.1-70B-instruct", "llama70")
            )
            if not name.startswith("ref-"):
                short = name[:8]
            label = f"dsref-stream-{short}-b{len(own) + 1:02}"
            job = dict(
                name=label,
                experiment_root=str(root),
                streaming=True,
                dataset="stream",
                groups=ready,
                model_name=name,
                model=config["model"],
                tokenizer=config["tokenizer"],
                responses=str(path),
                responses_sha256=sha,
                expected_records=[
                    [r["dataset"], r["teacher"], r["prompt_id"]] for r in rows
                ],
                gpu_count=2 if config.get("gpu_memory_gib") else 1,
                activation_policy_file=str(policy),
                activation_policy_sha256=digest(policy.read_bytes()),
                activation_checkpointing={"backbone": False, "head": False},
            )
            task_id = queue.enqueue(
                REPO,
                commit,
                "src/experiments/dataset_reference_nll/score_dataset.py",
                job,
                [RUNNER],
                github_user,
            )
            receipt = dict(
                task_id=task_id,
                name=label,
                model_name=name,
                groups=ready,
                responses=len(rows),
                gpu_count=job["gpu_count"],
                commit=commit,
            )
            append(receipts, receipt)
            print(json.dumps(receipt), flush=True)
        tasks = snapshot_tasks(root)
        completed = {
            (t["parsed_config"]["model_name"], *group)
            for t in tasks
            if t["status"] == "succeeded"
            for group in t["parsed_config"]["groups"]
        }
        task_counts = {
            s: sum(t["status"] == s for t in tasks)
            for s in ("queued", "running", "succeeded", "failed")
        }
        atomic(
            root / "pipeline_state.json",
            dict(
                phase="Concurrent generation and GPU scoring",
                commit=commit,
                updated=time.time(),
                task_counts=task_counts,
                complete_generation_groups=len(available),
                generation_groups_expected=64,
                scored_model_groups=len(completed),
                model_groups_expected=832,
                dataset_rankings_expected=72,
            ),
        )
        if len(completed) == 832 and (root / "generation_complete.json").exists():
            finish(root, tasks, configs)
            atomic(
                root / "pipeline_state.json",
                dict(
                    phase="complete",
                    commit=commit,
                    updated=time.time(),
                    task_counts=task_counts,
                    dataset_rankings=72,
                ),
            )
            return
        time.sleep(10)
    raise TimeoutError("Streaming monitor exceeded 72 hours")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--github-user", required=True)
    args = parser.parse_args()
    # One-shot nonblocking ownership probe, never replace/remove this lock file.
    with (args.root / "streaming.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.commit, args.github_user)


if __name__ == "__main__":
    main()
