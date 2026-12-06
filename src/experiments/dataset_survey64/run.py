"""Complete 50 paired prompts across eight teachers dataset by dataset."""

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
        atomic(root / "schedule.json", dict(dataset_order=[m["dataset"] for m in order],
            policy="One dataset at a time; missing pair count then mean input bytes; dynamic workers concentrate on stragglers",
            workers=workers, reasoning=True, target_per_teacher=50))
        for m in order:
            status = coverage(root, manifest)
            status["active_dataset"] = m["dataset"]
            atomic(root / "survey_progress.json", status)
            if all(n == 50 for n in status["by_dataset_teacher"][m["dataset"]].values()):
                continue
            for attempt in range(3):
                if (root / "generation_pause_requested.json").exists():
                    return False
                done = {(r["teacher"],r["prompt_id"]) for r in read_rows(root / "generation/responses.jsonl")}
                requested = {(r["teacher"],r["prompt_id"]) for r in read_rows(root / "generation/requests.jsonl") if r["dataset"]==m["dataset"]}
                for teacher, prompt_id in sorted(requested-done):
                    append(root / "retry_authorizations.jsonl", dict(teacher=teacher,prompt_id=prompt_id,
                        reason="user_requested_completion_of_missing_responses",time=time.time(),attempt=attempt,
                        authorization="Generate 50 prompts per dataset across all teachers; maximize completed datasets"))
                if generate(root,workers,datasets={m["dataset"]:m["category"]},limit=50,
                            balanced=True,allow_subset=True,dynamic_workers=True):
                    break
            # Unresolved failures do not prevent finishing other datasets.
        status=coverage(root,manifest)
        atomic(root / "survey_progress.json",status)
        atomic(root / "finished.json",dict(status,complete=status["completed_datasets"]==64))
        return status["completed_datasets"]==64


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=256);args=parser.parse_args()
    raise SystemExit(0 if run(args.root,args.workers) else 2)
