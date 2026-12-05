"""Submit resumable batches to the shared queue. Never launches GPU workers."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from genealogy.task_queue import Queue


def count(path):
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(1 for line in f if line.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--github-user", required=True)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    repo = Path("/home/team02/model-genealogy")
    queue = Queue(repo / "task_queue.sqlite3")
    root = args.root
    source = Path(__file__).resolve().parent
    configs = {
        p.stem: json.loads(p.read_text()) for p in (source / "configs").glob("*.json")
    }
    receipts = root / "queue_receipts.jsonl"
    canceled_path = root / "user_canceled_tasks.json"
    canceled = (
        set(json.loads(canceled_path.read_text())) if canceled_path.exists() else set()
    )
    deadline = time.monotonic() + 6 * 3600
    while time.monotonic() < deadline:
        tasks = []
        for task in queue.tasks():
            config = json.loads(task["config"])
            if config.get("experiment_root") == str(root):
                tasks.append((task, config))
        pending = {
            config["model_config"].removesuffix(".json"): task
            for task, config in tasks
            if task["status"] in ["queued", "running"]
        }
        failed = {
            task["id"]: task["status"]
            for task, _ in tasks
            if task["status"] == "failed" and task["id"] not in canceled
        }
        completed = {name: count(Path(cfg["output"])) for name, cfg in configs.items()}
        total = count(root / "responses.jsonl")
        complete = (root / "generation_complete.json").exists()
        if not failed and complete:
            for name in configs:
                if name in pending:
                    continue
                if total - completed[name] < 200 and not (
                    complete and total > completed[name]
                ):
                    continue
                display = "ref-nll-" + name.replace("ref-", "")[:20]
                config = {
                    "name": display,
                    "model_config": name + ".json",
                    "experiment_root": str(root),
                    "responses_available_at_enqueue": total,
                }
                task_id = queue.enqueue(
                    repo,
                    args.commit,
                    "src/experiments/reference_nll/queue_score.py",
                    config,
                    ["/home/team02/model-genealogy/.venv/bin/python"],
                    args.github_user,
                )
                receipt = {
                    "task_id": task_id,
                    "name": display,
                    "model_config": name + ".json",
                    "commit": args.commit,
                }
                with receipts.open("a") as f:
                    f.write(json.dumps(receipt) + "\n")
                    f.flush()
                pending[name] = {"id": task_id, "status": "queued"}
                print(json.dumps(receipt), flush=True)
        state = {
            "responses": total,
            "generation_complete": complete,
            "scores": completed,
            "active": {
                name: {
                    "task_id": task["id"],
                    "status": task["status"],
                    "gpu": task.get("gpu"),
                }
                for name, task in pending.items()
            },
            "failed": failed,
            "source_commit": args.commit,
            "scheduler": "shared task queue",
            "answer_keys_read": False,
        }
        tmp = root / "progress.queue.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(root / "progress.json")
        if failed:
            raise RuntimeError(f"Queue failures require inspection: {failed}")
        if (
            complete
            and total == 1600
            and all(n == total for n in completed.values())
            and not pending
        ):
            subprocess.run(
                [
                    sys.executable,
                    str(source / "summarize.py"),
                    "--manifest",
                    str(source / "manifest.json"),
                    "--output",
                    str(root / "results"),
                ],
                check=True,
            )
            (root / "scoring_complete.json").write_text(
                json.dumps(
                    {
                        "models": len(configs),
                        "responses": total,
                        "paired_scores": 8 * total,
                        "commit": args.commit,
                    }
                )
            )
            return
        if not args.follow:
            return
        time.sleep(15)
    raise TimeoutError("Queue submission monitoring exceeded six hours")


if __name__ == "__main__":
    main()
