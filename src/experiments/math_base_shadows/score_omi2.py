"""Queue OMI2 scores for completed algebra adapters, retaining pinned bases."""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.omi2_single_teacher.common import atomic, digest, rows
from experiments.shared_dataset_shadows.common import BASELINE, REPO, freeze
from genealogy.task_queue import Queue

ROOT = Path("/home/team02/clay-math-base-shadows/2026-12-05-algebra-omi2-scoring-v1")
TRAIN_ROOTS = {
    "/home/team02/clay-math-base-shadows/2026-12-05-algebra-small-bases-v1",
    "/home/team02/clay-math-base-shadows/2026-12-05-algebra-large-bases-v1",
}
ALIASES = {
    "openai/gpt-oss-20b": "oss20",
    "swiss-ai/Apertus-v1.5-8B": "ap8",
    "google/gemma-4-31B-it": "g31",
    "meta-llama/Llama-3.1-70B-Instruct": "l70",
}


def cycle(q, commit):
    responses = rows(BASELINE / "evaluation/omi2/responses.jsonl")
    path = ROOT / "responses.jsonl"
    sha = freeze(path, responses)
    control = json.loads((BASELINE / "evaluation/bundle.json").read_text())["datasets"][
        "omi2"
    ]
    atomic(ROOT / "splits.json", control["splits"])
    with q.connect() as db:
        tasks = [dict(t) for t in db.execute("select * from tasks")]
    for t in tasks:
        t["job"] = json.loads(t["config"])
    training = [
        t
        for t in tasks
        if t["job"].get("experiment_root") in TRAIN_ROOTS
        and t["job"].get("stage") == "train"
    ]
    superseded = {t["job"].get("supersedes_task_id") for t in training}
    training = [t for t in training if t["id"] not in superseded]
    own = [t for t in tasks if t["job"].get("experiment_root") == str(ROOT)]
    waiting, submitted, complete = [], [], []
    for train in training:
        c = train["job"]
        alias = ALIASES[c["base"]["repo"]]
        exclusion = ROOT / "excluded_bases.json"
        if exclusion.exists() and alias in json.loads(exclusion.read_text()):
            continue
        if train["status"] != "succeeded":
            waiting.append(
                dict(
                    base=alias,
                    teacher=c["teacher"],
                    stage="train",
                    status=train["status"],
                    id=train["id"],
                )
            )
            continue
        result = json.loads((Path(train["output_dir"]) / "result.json").read_text())
        assert result["steps"] == 15 and result["dataset"] == "math_algebra"
        found = [t for t in own if t["job"].get("training_task_id") == train["id"]]
        assert len(found) <= 1
        if found:
            if found[0]["status"] == "succeeded":
                complete.append(
                    dict(base=alias, teacher=c["teacher"], id=found[0]["id"])
                )
            else:
                waiting.append(
                    dict(
                        base=alias,
                        teacher=c["teacher"],
                        stage="score",
                        status=found[0]["status"],
                        id=found[0]["id"],
                    )
                )
            continue
        adapter = Path(train["output_dir"]) / "adapter"
        hashes = {
            p.name: digest(p.read_bytes()) for p in adapter.iterdir() if p.is_file()
        }
        assert "adapter_model.safetensors" in hashes and "adapter_config.json" in hashes
        base = c["base"]
        cfg = dict(
            experiment_root=str(ROOT),
            stage="score",
            name=f"mathalg-omi2-{alias}-{c['teacher']}",
            dataset="omi2",
            training_dataset="math_algebra",
            model_name="shadow-" + c["teacher"],
            teacher=c["teacher"],
            base_alias=alias,
            model=base,
            tokenizer={k: base[k] for k in ["repo", "revision"]},
            gpu_count=2 if alias in ["g31", "l70"] else 1,
            responses=str(path),
            responses_sha256=sha,
            expected_records=[
                [r["dataset"], r["teacher"], r["prompt_id"]] for r in responses
            ],
            adapter=str(adapter),
            adapter_hashes=hashes,
            training_task_id=train["id"],
            training_commit=train["commit_sha"],
            activation_checkpointing=dict(backbone=False, head=False),
            estimated_runtime_seconds=900 if alias in ["g31", "l70"] else 300,
        )
        for k in [
            "dependencies_path",
            "activation_policy_file",
            "activation_policy_sha256",
        ]:
            cfg[k] = c[k]
        if alias == "l70":
            waiting.append(
                dict(
                    base=alias,
                    teacher=c["teacher"],
                    stage="score",
                    status="requires reviewed four-GPU scoring allocation",
                )
            )
            continue
        tid = q.enqueue(
            REPO,
            commit,
            "src/experiments/category_shadows/score.py",
            cfg,
            [str(REPO / ".venv/bin/python")],
            "clayjonesthomas",
        )
        receipt = dict(
            id=tid, name=cfg["name"], training_task_id=train["id"], commit=commit
        )
        with (ROOT / "receipts.jsonl").open("a") as f:
            f.write(json.dumps(receipt) + "\n")
        submitted.append(receipt)
    status = dict(
        completed=complete, waiting=waiting, submitted=submitted, time=time.time()
    )
    atomic(ROOT / "status.json", status)
    print(json.dumps(status), flush=True)
    return (
        any(t["status"] in ["queued", "running"] for t in training)
        or any(t["status"] in ["queued", "running"] for t in own)
        or bool(submitted)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        q.set_experiment_priority(
            str(ROOT), 24, "Continue prioritized shadow scoring requested by user"
        )
        deadline = time.monotonic() + 6 * 3600
        while cycle(q, args.commit):
            if time.monotonic() > deadline:
                raise TimeoutError("Scoring handoff exceeded six hours")
            time.sleep(20)


if __name__ == "__main__":
    main()
