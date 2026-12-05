"""CPU-only teacher generation, followed by shared-queue GPU scoring."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--github-user", required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    source = Path(__file__).resolve().parent
    root = args.root
    generation = root / "generation"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(source / "generate.py"),
            "--output",
            str(generation),
            "--generate",
            "--workers",
            str(args.workers),
            "--acknowledge-interrupted",
        ],
        check=True,
    )
    data = (generation / "responses.jsonl").read_bytes()
    marker = json.loads((generation / "generation_complete.json").read_text())
    if hashlib.sha256(data).hexdigest() != marker["responses_sha256"]:
        raise ValueError("Response checksum mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 1600 or len({(r["teacher"], r["prompt_id"]) for r in rows}) != 1600:
        raise ValueError("Expected 1,600 unique teacher/prompt responses")
    tmp = root / "responses.complete.tmp"
    tmp.write_bytes(data)
    tmp.replace(root / "responses.jsonl")
    (root / "generation_complete.json").write_text(json.dumps(marker))
    # Do not expose the API key to subsequent queue/submission processes.
    os.environ.pop("OPENROUTER_API_KEY", None)
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(source / "queue_submit.py"),
            "--root",
            str(root),
            "--commit",
            args.commit,
            "--github-user",
            args.github_user,
            "--follow",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
