"""Independent teacher queues race through a shared dataset priority order."""

import argparse
import collections
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset_reference_nll"))
from common import TEACHERS, append, atomic, read_rows
from generate import generate


def coverage(root, manifest):
    rows = read_rows(root / "generation/responses.jsonl")
    counts = collections.Counter((r["dataset"], r["teacher"]) for r in rows)
    cells = {m["dataset"]: {t: counts[m["dataset"], t] for t in TEACHERS} for m in manifest}
    return dict(completed_datasets=sum(all(n == 50 for n in c.values()) for c in cells.values()),
                total_datasets=64, responses=len(rows), expected=25600, by_dataset_teacher=cells,
                recorded_response_cost=sum(r["usage"]["cost"] for r in rows), time=time.time())


def run(root, workers):
    manifest = json.loads((root / "probes/manifest.json").read_text())
    assert len(manifest) == 64
    with (root / "generation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = coverage(root, manifest)
        # Finish near-complete datasets first; then shorter prompts as a latency proxy.
        order = sorted(manifest, key=lambda m: (
            400 - sum(initial["by_dataset_teacher"][m["dataset"]].values()),
            m.get("mean_prompt_bytes", 0), m["dataset"]))
        dataset_order = [m["dataset"] for m in order]
        atomic(root / "schedule.json", dict(dataset_order=dataset_order,
            policy="Independent teacher queues; no dataset barrier; each teacher finishes its current dataset before proceeding",
            workers=workers, reasoning=True, target_per_teacher=50))
        status = coverage(root, manifest)
        status["mode"] = "independent_teacher_queues"
        atomic(root / "survey_progress.json", status)
        for attempt in range(3):
            if (root / "generation_pause_requested.json").exists():
                return False
            done = {(r["teacher"],r["prompt_id"]) for r in read_rows(root / "generation/responses.jsonl")}
            requested = {(r["teacher"],r["prompt_id"]) for r in read_rows(root / "generation/requests.jsonl")}
            for teacher, prompt_id in sorted(requested-done):
                append(root / "retry_authorizations.jsonl", dict(teacher=teacher,prompt_id=prompt_id,
                    reason="user_requested_completion_of_missing_responses",time=time.time(),attempt=attempt,
                    authorization="Complete 50 prompts per teacher; user requests independent teachers racing ahead"))
            if generate(root,workers,datasets={m["dataset"]:m["category"] for m in manifest},
                        limit=50,dataset_order=dataset_order):
                break
        status=coverage(root,manifest)
        atomic(root / "survey_progress.json",status)
        atomic(root / "finished.json",dict(status,complete=status["completed_datasets"]==64))
        return status["completed_datasets"]==64


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=256);args=parser.parse_args()
    raise SystemExit(0 if run(args.root,args.workers) else 2)
