"""Cooperate across two separately reserved shared-queue GPU slots.

The primary uses both GPUs only while both matching tasks remain running on the
same host. The companion retains its queue reservation until the primary exits.
Neither task claims an unreserved GPU or starts the shared controller.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

DATABASE = "/home/team02/model-genealogy/task_queue.sqlite3"


def pair_tasks(group):
    with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True, timeout=5) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT id,status,gpu,host,config,commit_sha FROM tasks WHERE script = ?",
            ("src/experiments/reference_nll/queue_dual_score.py",),
        ).fetchall()
    tasks = {}
    for row in rows:
        config = json.loads(row["config"])
        if config.get("group") == group:
            if config["role"] in tasks:
                raise ValueError("Duplicate reservation role")
            tasks[config["role"]] = dict(row)
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    deadline = time.monotonic() + 2 * 3600
    own_id = os.environ["TASK_ID"]
    while time.monotonic() < deadline:
        pair = pair_tasks(cfg["group"])
        own = pair[cfg["role"]]
        assert own["id"] == own_id and own["status"] == "running"
        if any(t["status"] == "failed" for t in pair.values()):
            raise RuntimeError("Paired queue reservation failed")
        if cfg["role"] == "companion":
            if pair.get("primary", {}).get("status") == "succeeded":
                return
        elif len(pair) == 2 and all(t["status"] == "running" for t in pair.values()):
            primary, companion = pair["primary"], pair["companion"]
            assert primary["host"] == companion["host"]
            assert primary["commit_sha"] == companion["commit_sha"]
            assert primary["gpu"] != companion["gpu"]
            assert os.environ["CUDA_VISIBLE_DEVICES"] == primary["gpu"]
            gpus = primary["gpu"] + "," + companion["gpu"]
            config = Path(__file__).with_name("llama_configs") / cfg["model_config"]
            assert config.parent == Path(__file__).with_name("llama_configs")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, TASK_RESERVED_GPUS=gpus)
            print(json.dumps({"reserved_gpus": gpus, "paired_tasks": pair}), flush=True)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("score.py")),
                    "--config",
                    str(config),
                ],
                env=env,
            )
            try:
                while proc.poll() is None:
                    current = pair_tasks(cfg["group"])
                    if time.monotonic() >= deadline or any(
                        current[role]["status"] != "running" for role in pair
                    ):
                        raise RuntimeError(
                            "Paired reservation ended or scoring timed out"
                        )
                    time.sleep(2)
                if proc.returncode:
                    raise RuntimeError(f"Scoring exited with {proc.returncode}")
                return
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        time.sleep(2)
    raise TimeoutError("Paired reservation wait expired")


if __name__ == "__main__":
    main()
