"""Resume pinned score jobs on empty GPUs as response batches arrive.

Never reads answer keys. Holds failed tasks for inspection, never auto-retries.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def count(path):
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(1 for line in f if line.strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--gpus", default="3,4,6,7")
    args = p.parse_args()
    root = args.root
    source = Path(__file__).resolve().parent
    jobs = {p.stem: p for p in (source / "configs").glob("*.json")}
    configs = {name: json.loads(path.read_text()) for name, path in jobs.items()}
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    active = {}
    failed = {}
    attempts = {}
    started = time.monotonic()
    gpus = args.gpus.split(",")

    def stop(_signal, _frame):
        raise KeyboardInterrupt("Supervisor stopped")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while time.monotonic() - started < 6 * 3600:
            for name, (process, gpu, log) in list(active.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    del active[name]
                    if code:
                        failed[name] = {"exit_code": code, "gpu": gpu}
            total = count(root / "responses.jsonl")
            completed = {
                name: count(Path(cfg["output"])) for name, cfg in configs.items()
            }
            generation_complete = (root / "generation_complete.json").exists()
            atomic(
                root / "progress.json",
                {
                    "responses": total,
                    "generation_complete": generation_complete,
                    "scores": completed,
                    "active": {
                        name: {"pid": p.pid, "gpu": gpu}
                        for name, (p, gpu, _) in active.items()
                    },
                    "failed": failed,
                    "source_commit": args.commit,
                    "answer_keys_read": False,
                },
            )
            if failed:
                if not active:
                    raise RuntimeError(f"Scoring held after failures: {failed}")
                time.sleep(5)
                continue
            if (
                generation_complete
                and total == 1600
                and all(n == total for n in completed.values())
                and not active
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
                atomic(
                    root / "scoring_complete.json",
                    {
                        "models": len(jobs),
                        "responses": total,
                        "paired_scores": 8 * total,
                        "commit": args.commit,
                    },
                )
                return
            for gpu in gpus:
                if any(gpu == item[1] for item in active.values()):
                    continue
                ready = sorted(
                    [
                        name
                        for name in jobs
                        if name not in active
                        and (
                            total - completed[name] >= 200
                            or (generation_complete and total > completed[name])
                        )
                    ],
                    key=lambda name: (completed[name], name),
                )
                if not ready:
                    break
                used = int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            gpu,
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=10,
                    ).strip()
                )
                if used:
                    continue
                name = ready[0]
                attempts[name] = attempts.get(name, 0) + 1
                log = (logs / f"{name}-attempt-{attempts[name]:03d}.log").open("x")
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=gpu,
                    HF_HOME="/home/team02/hf-cache",
                    TASK_COMMIT=args.commit,
                    TOKENIZERS_PARALLELISM="false",
                )
                for key in [
                    "HF_HUB_CACHE",
                    "HUGGINGFACE_HUB_CACHE",
                    "TRANSFORMERS_CACHE",
                ]:
                    env.pop(key, None)
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(source / "score.py"),
                        "--config",
                        str(jobs[name]),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                active[name] = (process, gpu, log)
                print(
                    json.dumps(
                        {
                            "started": name,
                            "gpu": gpu,
                            "pid": process.pid,
                            "responses_available": total,
                        }
                    ),
                    flush=True,
                )
            time.sleep(5)
        raise TimeoutError(
            "Six-hour supervisor limit reached; inspect existing processes"
        )
    finally:
        for process, gpu, log in active.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            log.close()


if __name__ == "__main__":
    main()
