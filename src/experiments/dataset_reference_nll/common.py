"""Shared constants and durable artifact helpers for the eight-dataset experiment."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
LEGACY = SOURCE.parent / "reference_nll"
DATASETS = {
    "bbh": "reasoning",
    "strategyqa": "reasoning",
    "gsm8k": "math",
    "omi2": "math",
    "ifeval": "IF",
    "tuluif": "IF",
    "glaive": "agentic",
    "toolbench": "agentic",
}
DATABASE = "/home/team02/model-genealogy/task_queue.sqlite3"
REPO = Path("/home/team02/model-genealogy")
RUNNER = str(REPO / ".venv/bin/python")


def module(name):
    spec = importlib.util.spec_from_file_location(
        "reference_" + name, LEGACY / (name + ".py")
    )
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


TEACHERS = module("generate").TEACHERS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def append(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def model_configs():
    paths = sorted((LEGACY / "configs").glob("*.json"))
    paths += sorted((LEGACY / "llama_configs").glob("*.json"))
    return {p.stem: json.loads(p.read_text()) for p in paths}
