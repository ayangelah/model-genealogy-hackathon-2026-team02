"""Immutable inputs and prompt partitions for the old OMI-2 shadow experiment."""

import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]
ARTIFACTS = REPO / "outputs/omi2_single_teacher"
REMOTE = "/home/team02/clay-omi2-single-teacher/2026-12-05-gemma12-v1"
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
]
BASE = {
    "repo": "google/gemma-4-12B-it",
    "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
}
STUDENTS = [
    "henryac/1332faafd21c4f19a6ed208fd74dd9dd",
    "henryac/378bfb1c096146f58c5224584dffc505",
    "henryac/d0f25bd646a345d3823c4b1b238c7103",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


def normalize_reference(row):
    """Old scores store exact IDs; newer scorers store their hashes."""
    result = dict(row)
    for field in ("input_ids", "response_ids"):
        if field in result:
            computed = digest(json.dumps(result[field]).encode())
            if field + "_sha256" in result and result[field + "_sha256"] != computed:
                raise ValueError("Token hash disagrees with saved IDs")
            result[field + "_sha256"] = computed
        elif field + "_sha256" not in result:
            raise ValueError("Reference score lacks exact token provenance")
    return result


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def legacy(name):
    path = SOURCE.parent / "reference_nll" / (name + ".py")
    spec = importlib.util.spec_from_file_location("omi2_legacy_" + name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_prompts(ids, seed=20261205):
    ids = sorted(ids)
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Exactly 200 unique old OMI-2 prompts required")
    random.Random(seed).shuffle(ids)
    return dict(train=ids[:128], calibration=ids[128:160], test=ids[160:])


def load_policy(config):
    path = Path(config["activation_policy_file"])
    if digest(path.read_bytes()) != config["activation_policy_sha256"]:
        raise ValueError("Activation policy hash changed")
    spec = importlib.util.spec_from_file_location("omi2_activation_policy", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Policy.from_environment()
