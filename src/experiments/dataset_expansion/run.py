"""Generate all first-100 pairs before any second-100 pairs; CPU APIs only."""

import argparse
import fcntl
import sys
import time
from pathlib import Path

from build_probes import SPECS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset_reference_nll"))
from common import append, atomic, read_rows
from generate import generate


def run(root, workers):
    with (root / "generation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for limit in (100, 200):
            for attempt in range(3):
                if (root / "generation_pause_requested.json").exists():
                    return False
                done = {(x["teacher"], x["prompt_id"]) for x in read_rows(root / "generation/responses.jsonl")}
                requested = {(x["teacher"], x["prompt_id"]) for x in read_rows(root / "generation/requests.jsonl")}
                for teacher, prompt_id in sorted(requested - done):
                    append(root / "retry_authorizations.jsonl", dict(teacher=teacher, prompt_id=prompt_id,
                        reason="user_requested_completion_of_missing_responses", time=time.time(),
                        authorization="Generate first 200 datapoints against all teachers; prioritize even filling",
                        phase=limit, attempt=attempt))
                atomic(root / "phase.json", dict(limit=limit, attempt=attempt, time=time.time()))
                if generate(root, workers, datasets={n: s[0] for n, s in SPECS.items()}, limit=limit, balanced=True):
                    break
            else:
                atomic(root / "finished.json", dict(complete=False, phase=limit, time=time.time()))
                return False
        atomic(root / "finished.json", dict(complete=True, responses=12800, time=time.time()))
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=256)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.workers) else 2)
