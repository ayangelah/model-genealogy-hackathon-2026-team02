"""CPU-only completion monitor; freeze all-nine rankings without answer keys."""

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
    receipt = json.loads((args.root / "llama_queue_receipt.json").read_text())
    ids = [r["id"] for r in receipt["tasks"]]
    assert len(ids) == 4
    deadline = time.monotonic() + 2 * 3600
    while time.monotonic() < deadline:
        with sqlite3.connect(
            "file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro",
            uri=True,
            timeout=5,
        ) as db:
            statuses = dict(
                db.execute(
                    "SELECT id,status FROM tasks WHERE id IN (?,?,?,?)", ids
                ).fetchall()
            )
        if "failed" in statuses.values():
            raise RuntimeError(f"Llama scoring task failed: {statuses}")
        if (
            len(statuses) == 4
            and set(statuses.values()) == {"succeeded"}
            and (args.root / "scoring_complete.json").exists()
        ):
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("summarize.py")),
                    "--manifest",
                    str(Path(__file__).with_name("manifest_all9.json")),
                    "--output",
                    str(args.root / "results-all9"),
                ],
                check=True,
            )
            (args.root / "scoring_all9_complete.json").write_text(
                json.dumps(
                    {
                        "students": 9,
                        "paired_scores": 14400,
                        "commit": receipt["commit"],
                        "answer_keys_read": False,
                    }
                )
            )
            return
        time.sleep(15)
    raise TimeoutError("Llama completion monitor timed out")


if __name__ == "__main__":
    main()
