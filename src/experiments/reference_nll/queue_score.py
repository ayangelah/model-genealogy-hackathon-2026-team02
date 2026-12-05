"""Shared-queue adapter; resume using the unchanged scientific configuration."""

import argparse
import json
import sys
from pathlib import Path

import score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    job = json.loads(args.config.read_text())
    name = job["model_config"]
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError("Expected a configuration filename")
    # Queue JSON formatting differs from the original configuration. Pass the
    # committed original bytes so validated completed rows remain resumable.
    config = Path(__file__).with_name("configs") / name
    sys.argv = [sys.argv[0], "--config", str(config)]
    score.main()


if __name__ == "__main__":
    main()
