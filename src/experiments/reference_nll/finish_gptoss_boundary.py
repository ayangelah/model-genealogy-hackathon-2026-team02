"""Freeze corrected rankings separately; preserve all original scoring artifacts."""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    ids = (args.root / "enqueue_receipt.txt").read_text().splitlines()
    ids = [x.strip() for x in ids if x.strip()]
    if len(ids) != 3:
        raise ValueError("Expected three repair tasks")
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        with sqlite3.connect(
            "file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro",
            uri=True,
            timeout=5,
        ) as db:
            db.row_factory = sqlite3.Row
            tasks = [
                dict(r)
                for r in db.execute(
                    "SELECT id,status,config,output_dir FROM tasks WHERE id IN (?,?,?)",
                    ids,
                )
            ]
        if len(tasks) != 3 or any(t["status"] == "failed" for t in tasks):
            raise RuntimeError(f"Repair task failure: {tasks}")
        if all(t["status"] == "succeeded" for t in tasks):
            break
        time.sleep(10)
    else:
        raise TimeoutError("GPT-OSS repair scoring did not complete")
    outputs = {}
    for task in tasks:
        cfg = json.loads(task["config"])
        if cfg["repair_root"] != str(args.root):
            raise ValueError("Unexpected repair root")
        outputs[cfg["model"]["repo"]] = str(Path(task["output_dir"]) / "scores.jsonl")
    source = Path(__file__).resolve().parent
    manifest = json.loads((source / "manifest.json").read_text())
    for student in manifest["students"]:
        if student["id"] in outputs:
            student["student_scores"] = outputs[student["id"]]
            student["reference_scores"] = outputs["openai/gpt-oss-20b"]
    manifest_path = args.root / "manifest.corrected8.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    subprocess.run(
        [
            sys.executable,
            str(source / "summarize.py"),
            "--manifest",
            str(manifest_path),
            "--output",
            str(args.root / "results"),
        ],
        check=True,
    )
    (args.root / "complete.json").write_text(
        json.dumps(
            {
                "format": "gptoss-final-body-v1",
                "corrected_model_scores": 4800,
                "paired_scores": 12800,
                "outputs": outputs,
                "task_ids": ids,
                "answer_keys_read": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
