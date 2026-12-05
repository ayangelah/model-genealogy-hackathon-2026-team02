"""Minimal queue contract example; no model loading or GPU computation."""

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
args = parser.parse_args()
config = json.loads(args.config.read_text())
result = {
    "name": config["name"],
    "value": config["value"],
    "task_id": os.environ["TASK_ID"],
}
Path(os.environ["TASK_OUTPUT_DIR"], "result.json").write_text(json.dumps(result) + "\n")
print(json.dumps(result), flush=True)
