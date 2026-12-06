"""Generation-only resumption after explicit user authorization; no GPU scoring."""

import argparse
import fcntl
import time
from pathlib import Path

from common import append, atomic, read_rows
from generate import generate


def resume(root, workers=128, attempts=3):
    root = Path(root)
    with (root / "resume_generation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(attempts):
            if (root / "generation_pause_requested.json").exists():
                return False
            done = {
                (r["teacher"], r["prompt_id"])
                for r in read_rows(root / "generation/responses.jsonl")
            }
            requested = {
                (r["teacher"], r["prompt_id"])
                for r in read_rows(root / "generation/requests.jsonl")
            }
            for teacher, prompt_id in sorted(requested - done):
                append(root / "retry_authorizations.jsonl", dict(
                    teacher=teacher, prompt_id=prompt_id,
                    reason="user_requested_completion_of_missing_responses",
                    authorization="finish generation for the 8 original datasets, 200 datapoints, all teachers",
                    attempt=attempt, time=time.time(),
                ))
            if generate(root, workers):
                atomic(root / "generation_resume_finished.json", dict(
                    complete=True, attempts=attempt + 1, time=time.time(),
                ))
                return True
        atomic(root / "generation_resume_finished.json", dict(
            complete=False, attempts=attempts, time=time.time(),
        ))
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()
    raise SystemExit(0 if resume(args.root, args.workers) else 2)
