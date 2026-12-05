"""CPU preparation and prioritized shared-queue scoring for pinned private students."""

import argparse
import concurrent.futures
import json
import os
import sqlite3
import time
from pathlib import Path

from analyze import paired_ranking
from common import (
    DATABASE,
    DATASETS,
    REPO,
    RUNNER,
    append,
    atomic,
    digest,
    read_rows,
)
from win_counts import summarize

from genealogy.task_queue import Queue


def run(root, public, commit):
    os.environ["HF_HOME"] = "/home/team02/hf-cache"

    configs = json.loads(Path(__file__).with_name("private20_configs.json").read_text())
    root.mkdir(exist_ok=True)
    atomic(root / "configs.json", configs)
    queue = Queue(Path(DATABASE))
    with queue.connect() as db:
        priority = db.execute(
            "select coalesce(max(priority),0)+1 from experiment_priorities"
        ).fetchone()[0]
    queue.set_experiment_priority(
        str(root),
        priority,
        "User requested private scoring ahead of other queued tasks",
    )
    responses = public / "generation/responses.jsonl"
    rows = read_rows(responses)
    assert len(rows) == 1280
    policy = public / "shared/activation_checkpointing.py"
    atomic(
        root / "inputs.json",
        dict(
            public_root=str(public),
            responses_sha256=digest(responses.read_bytes()),
            priority=priority,
            points=20,
            students=34,
        ),
    )

    def prepare(item):
        name, c = item
        model = c["model"]
        cache = Path(model["snapshot_path"])
        if cache.name != model["revision"]:
            raise ValueError("Snapshot path is not the pinned revision")
        index = cache / "model.safetensors.index.json"
        weights = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.exists()
            else {p.name for p in cache.glob("*.safetensors")}
        )
        if not weights or any(not (cache / f).exists() for f in weights):
            raise RuntimeError("Pinned system-cache weights are incomplete")
        return name, c

    failures = {}
    with queue.connect() as db:
        tasks = {
            json.loads(t["config"])["model_name"]: t["id"]
            for t in db.execute("select id,config from tasks")
            if json.loads(t["config"]).get("experiment_root") == str(root)
        }
    items = sorted(
        ((n, c) for n, c in configs.items() if n not in tasks),
        key=lambda x: (x[1]["gpu_count"] == 2, not x[1]["cached"], x[0]),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(prepare, item): item[0] for item in items}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                name, c = future.result()
                job = dict(
                    name="dsref20-private-" + name[:8],
                    experiment_root=str(root),
                    dataset="baseline20-private",
                    model_name=name,
                    model=c["model"],
                    tokenizer=c["tokenizer"],
                    responses=str(responses),
                    responses_sha256=digest(responses.read_bytes()),
                    expected_records=[
                        [r["dataset"], r["teacher"], r["prompt_id"]] for r in rows
                    ],
                    gpu_count=c["gpu_count"],
                    activation_policy_file=str(policy),
                    activation_policy_sha256=digest(policy.read_bytes()),
                    activation_checkpointing=dict(backbone=False, head=False),
                )
                task = queue.enqueue(
                    REPO,
                    commit,
                    "src/experiments/dataset_reference_nll/score_dataset.py",
                    job,
                    [RUNNER],
                    "clayjonesthomas",
                )
                tasks[name] = task
                append(
                    root / "queue_receipts.jsonl",
                    dict(
                        task_id=task,
                        name=job["name"],
                        model_name=name,
                        priority=priority,
                    ),
                )
            except Exception as exc:
                failures[name] = dict(type=type(exc).__name__, error=str(exc)[:1000])
            atomic(
                root / "preparation.json",
                dict(
                    enqueued=tasks, failures=failures, expected=34, updated=time.time()
                ),
            )
    while True:
        with sqlite3.connect("file:" + DATABASE + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            all_tasks = [dict(r) for r in db.execute("select * from tasks")]
        own = [t for t in all_tasks if t["id"] in tasks.values()]
        counts = {
            s: sum(t["status"] == s for t in own)
            for s in ["queued", "running", "succeeded", "failed"]
        }
        atomic(
            root / "pipeline_state.json",
            dict(
                task_counts=counts,
                preparation_failures=failures,
                expected=34,
                updated=time.time(),
            ),
        )
        outputs = {}
        for t in all_tasks:
            c = json.loads(t["config"])
            if t["status"] == "succeeded" and c.get("experiment_root") in [
                str(root),
                str(public),
            ]:
                p = Path(t["output_dir"]) / "scores.jsonl"
                result = json.loads((p.parent / "result.json").read_text())
                assert digest(p.read_bytes()) == result["scores_sha256"]
                outputs[c["model_name"]] = read_rows(p)
        results = {}
        for name, c in configs.items():
            ref = c["reference_name"]
            if name not in outputs or ref not in outputs:
                continue
            results[name] = {}
            for d in DATASETS:
                pids = [
                    p["prompt_id"]
                    for p in read_rows(public / "probes" / (d + ".jsonl"))
                ]
                student = [r for r in outputs[name] if r["dataset"] == d]
                reference = [r for r in outputs[ref] if r["dataset"] == d]
                results[name][d] = dict(
                    ranking=paired_ranking(name, student, reference, pids),
                    wins=summarize(student, reference, pids),
                    reference_name=ref,
                    proxy_reference=c["proxy_reference"],
                )
        atomic(
            root / "rankings.json",
            dict(
                students=results,
                expected_students=34,
                complete_students=len(results),
                answer_keys_read=False,
            ),
        )
        if not counts["queued"] and not counts["running"]:
            atomic(
                root / "finished.json",
                dict(
                    scored_students=len(results),
                    expected=34,
                    preparation_failures=failures,
                    task_counts=counts,
                ),
            )
            return
        time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--commit", required=True)
    a = p.parse_args()
    run(a.root, a.public, a.commit)
