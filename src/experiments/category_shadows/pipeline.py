"""CPU-only server preparation, idempotent queue handoff, and artifact collection.

Run from a pinned server checkout. Default is a dry run; --enqueue submits jobs.
--watch keeps checking prerequisites, without retrying failed scientific tasks.
"""

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import DATASETS, PUBLIC, TEACHERS
from experiments.omi2_single_teacher.common import append, atomic, digest, rows
from genealogy.task_queue import Queue

REPO = Path("/home/team02/model-genealogy")
ROOT = Path("/home/team02/clay-category-shadows/2026-12-05-gemma12-80-v1")
GENERATIONS = Path(
    "/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-v1/generation"
)
SOURCE = Path(__file__).resolve().parent


def freeze(path, data):
    content = "".join(json.dumps(r) + "\n" for r in data).encode()
    if path.exists() and path.read_bytes() != content:
        raise ValueError("Frozen artifact changed: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
    return digest(content)


def completed_rows(task):
    output = Path(task["output_dir"])
    result = json.loads((output / "result.json").read_text())
    file = output / "scores.jsonl"
    if digest(file.read_bytes()) != result["scores_sha256"]:
        raise ValueError("Completed score checksum mismatch")
    return rows(file)


def identity(model):
    return model["repo"], model["revision"]


def cycle(queue, root, commit, enqueue=False):
    with queue.connect() as db:
        tasks = [dict(r) for r in db.execute("select * from tasks")]
    for t in tasks:
        t["job"] = json.loads(t["config"])
    own = [
        t
        for t in tasks
        if t["job"].get("experiment_root")
        in (str(root), str(root / "dependent-scoring"))
    ]
    planned = []
    waiting = []
    bundle = {"datasets": {}}
    submitted = []
    configs = {
        name: json.loads(
            (SOURCE.parent / "reference_nll/configs" / (name + ".json")).read_text()
        )
        for name in ["ref-gemma-4-12B-it", *PUBLIC]
    }
    models = {"base": configs["ref-gemma-4-12B-it"], **{s: configs[s] for s in PUBLIC}}
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        os.environ.pop(variable, None)
    from transformers import AutoTokenizer

    from experiments.category_shadows.score import encode

    tokenizer = AutoTokenizer.from_pretrained(
        models["base"]["tokenizer"]["repo"],
        revision=models["base"]["tokenizer"]["revision"],
        local_files_only=True,
    )
    # Only successful, checksummed prior caches with the same pinned models qualify.
    cache = {name: {} for name in models}
    cache_sources = {name: [] for name in models}
    for task in tasks:
        c = task["job"]
        if task["script"] not in {
            "src/experiments/dataset_reference_nll/score_dataset.py",
            "src/experiments/category_shadows/score.py",
        }:
            continue
        if (
            task["status"] != "succeeded"
            or not task["output_dir"]
            or c.get("adapter")
            or c.get("stage") == "train"
        ):
            continue
        if not c.get("model") or not c.get("tokenizer"):
            continue
        for name, spec in models.items():
            if identity(c["model"]) != identity(spec["model"]) or identity(
                c["tokenizer"]
            ) != identity(spec["tokenizer"]):
                continue
            if not all(
                (Path(task["output_dir"]) / name).exists()
                for name in ("scores.jsonl", "result.json")
            ):
                continue
            for r in completed_rows(task):
                if identity(r["model"]) != identity(spec["model"]) or identity(
                    r["tokenizer"]
                ) != identity(spec["tokenizer"]):
                    raise ValueError("Cache model metadata mismatch")
                k = (r["dataset"], r["teacher"], r["prompt_id"], r["response_sha256"])
                if k in cache[name] and abs(cache[name][k]["nll"] - r["nll"]) > 0.002:
                    raise ValueError("Conflicting cached scores")
                cache[name][k] = r
            cache_sources[name].append(task["id"])

    def propose(job, script):
        priority_file = root / "dependency_priority.json"
        if job.get("stage") == "score" and priority_file.exists():
            priority = json.loads(priority_file.read_text())
            if job.get("training_task_id") in priority["training_task_ids"]:
                job = dict(
                    job,
                    experiment_root=str(root / "dependent-scoring"),
                    parent_experiment_root=str(root),
                )

        planned.append(
            dict(
                name=job["name"],
                stage=job["stage"],
                records=len(job.get("expected_records", [])),
            )
        )
        if enqueue:
            tid = queue.enqueue(
                REPO,
                commit,
                script,
                job,
                [str(REPO / ".venv/bin/python")],
                "clayjonesthomas",
            )
            receipt = dict(id=tid, name=job["name"], commit=commit, stage=job["stage"])
            append(root / "evaluation_receipts.jsonl", receipt)
            submitted.append(receipt)

    for ds in DATASETS:
        split = json.loads((root / "inputs" / ("split-" + ds + ".json")).read_text())
        held = split["calibration"] + split["test"]
        assert len(set(held)) == 40
        raw = (GENERATIONS / (ds + ".jsonl")).read_bytes()
        source = [json.loads(x) for x in raw[: raw.rfind(b"\n") + 1].splitlines()]
        available = {}
        for r in source:
            k = (r["teacher"], r["prompt_id"])
            if k in available:
                raise ValueError("Duplicate generation")
            if digest(r["response"].encode()) != r["response_sha256"]:
                raise ValueError("Generation hash mismatch")
            available[k] = r
        pilot = [
            t
            for t in own
            if t["job"].get("stage") == "pilot"
            and t["job"].get("dataset") == ds
            and t["status"] == "succeeded"
        ]
        if len(pilot) != 1:
            raise ValueError("Expected one passed pilot")
        template = pilot[0]["job"]
        trained = {}
        for teacher in TEACHERS:
            group = [
                t
                for t in own
                if t["job"].get("stage") == "train"
                and t["job"].get("dataset") == ds
                and t["job"].get("teacher") == teacher
            ]
            if len(group) > 1:
                raise ValueError("Ambiguous training tasks")
            if not group:
                selected = [
                    available[teacher, p]
                    for p in split["train_candidates"]
                    if (teacher, p) in available
                ][:80]
                if len(selected) < 80:
                    waiting.append(
                        dict(
                            dataset=ds,
                            teacher=teacher,
                            reason="training inputs",
                            available=len(selected),
                        )
                    )
                    continue
                path = root / "inputs" / ("train-" + ds + "-" + teacher + ".jsonl")
                if path.exists():
                    selected = rows(path)
                    assert len(selected) == 80
                    assert len({r["prompt_id"] for r in selected}) == 80
                    for row in selected:
                        assert row["teacher"] == teacher
                        assert row["prompt_id"] in split["train_candidates"]
                        assert (
                            available[teacher, row["prompt_id"]]["response_sha256"]
                            == row["response_sha256"]
                        )
                sha = freeze(path, selected)
                job = dict(
                    template,
                    stage="train",
                    name="catshadow-" + ds + "-" + teacher,
                    teacher=teacher,
                    responses=str(path),
                    response_sha256=sha,
                    epochs=3,
                    learning_rate=1e-4,
                    weight_decay=0.0,
                    estimated_runtime_seconds=300,
                    pilot_task_id=pilot[0]["id"],
                    splits=dict(
                        train=[r["prompt_id"] for r in selected],
                        calibration=split["calibration"],
                        test=split["test"],
                    ),
                )
                job.pop("runtime_limit_seconds", None)
                job["scientific_config_sha256"] = digest(
                    json.dumps(job, sort_keys=True).encode()
                )
                propose(job, "src/experiments/category_shadows/train.py")
                continue
            task = group[0]
            c = task["job"]
            if set(c["splits"]["train"]) & set(held):
                raise ValueError("Train/evaluation leakage")
            if (
                c["splits"]["calibration"] != split["calibration"]
                or c["splits"]["test"] != split["test"]
            ):
                raise ValueError("Split changed")
            if task["status"] != "succeeded":
                waiting.append(
                    dict(
                        dataset=ds, teacher=teacher, reason="training " + task["status"]
                    )
                )
                continue
            training = rows(c["responses"])
            if (
                len(training) != 80
                or digest(Path(c["responses"]).read_bytes()) != c["response_sha256"]
            ):
                raise ValueError("Training input mismatch")
            if {r["prompt_id"] for r in training} != set(c["splits"]["train"]):
                raise ValueError("Training split mismatch")
            out = Path(task["output_dir"])
            result = json.loads((out / "result.json").read_text())
            if (
                result["steps"] != 15
                or result["teacher"] != teacher
                or result["dataset"] != ds
            ):
                raise ValueError("Incomplete training result")
            trained[teacher] = task
        needed = [(t, p) for p in held for t in TEACHERS]
        missing = [k for k in needed if k not in available]
        if missing:
            waiting.append(
                dict(dataset=ds, reason="held-out generations", missing=len(missing))
            )
            continue
        evaluation = [available[k] for k in needed]
        path = root / "evaluation" / ds / "responses.jsonl"
        sha = freeze(path, evaluation)
        basejob = dict(
            experiment_root=str(root),
            dataset=ds,
            gpu_count=1,
            responses=str(path),
            responses_sha256=sha,
            expected_records=[[ds, *k] for k in needed],
            activation_checkpointing=dict(backbone=False, head=False),
            activation_policy_file=template["activation_policy_file"],
            activation_policy_sha256=template["activation_policy_sha256"],
            dependencies_path=template["dependencies_path"],
            estimated_runtime_seconds=240,
        )
        signatures = {}
        for row in evaluation:
            x, y, _ = encode(tokenizer, row["prompt"], row["response"])
            signatures[(row["teacher"], row["prompt_id"])] = (
                digest(json.dumps(x).encode()),
                digest(json.dumps(y).encode()),
                len(y),
            )
        collected = {}
        provenance = []
        for name, spec in models.items():
            existing = [
                t
                for t in own
                if t["job"].get("stage") == "score"
                and t["job"].get("dataset") == ds
                and t["job"].get("model_name") == name
            ]
            found = []
            todo = []
            for r in evaluation:
                key = (ds, r["teacher"], r["prompt_id"], r["response_sha256"])
                candidate = cache[name].get(key)
                if (
                    candidate
                    and (
                        candidate["input_ids_sha256"],
                        candidate["response_ids_sha256"],
                        candidate["response_tokens"],
                    )
                    == signatures[(r["teacher"], r["prompt_id"])]
                ):
                    found.append(candidate)
                else:
                    todo.append(r)
            freeze(root / "evaluation" / ds / (name + "-cache.jsonl"), found) if not (
                root / "evaluation" / ds / (name + "-cache.jsonl")
            ).exists() else None
            if todo and not existing:
                sub = root / "evaluation" / ds / (name + "-missing.jsonl")
                subsha = freeze(sub, todo)
                job = dict(
                    basejob,
                    stage="score",
                    name="catnll-" + ds + "-" + name[:6],
                    model_name=name,
                    model=spec["model"],
                    tokenizer=spec["tokenizer"],
                    responses=str(sub),
                    responses_sha256=subsha,
                    expected_records=[[ds, r["teacher"], r["prompt_id"]] for r in todo],
                )
                propose(job, "src/experiments/category_shadows/score.py")
            if todo:
                waiting.append(
                    dict(
                        dataset=ds, model=name, reason="missing NLLs", missing=len(todo)
                    )
                )
            else:
                collected[name] = found
                provenance.extend(cache_sources[name])
        for teacher, task in trained.items():
            name = "shadow-" + teacher
            previous = [
                t
                for t in own
                if t["job"].get("stage") == "score"
                and t["job"].get("dataset") == ds
                and t["job"].get("model_name") == name
            ]
            if len(previous) > 1:
                raise ValueError("Duplicate shadow score task")
            if previous:
                if previous[0]["status"] == "succeeded":
                    collected[name] = completed_rows(previous[0])
                    provenance.append(previous[0]["id"])
                else:
                    waiting.append(
                        dict(dataset=ds, model=name, reason=previous[0]["status"])
                    )
                continue
            adapter = Path(task["output_dir"]) / "adapter"
            hashes = {
                p.name: digest(p.read_bytes())
                for p in sorted(adapter.iterdir())
                if p.is_file()
            }
            if (
                "adapter_model.safetensors" not in hashes
                or "adapter_config.json" not in hashes
            ):
                raise ValueError("Incomplete adapter")
            job = dict(
                basejob,
                stage="score",
                name="catnll-" + ds + "-" + teacher,
                model_name=name,
                model=models["base"]["model"],
                tokenizer=models["base"]["tokenizer"],
                adapter=str(adapter),
                adapter_hashes=hashes,
                training_task_id=task["id"],
            )
            propose(job, "src/experiments/category_shadows/score.py")
        if len(collected) == 12:
            bundle["datasets"][ds] = dict(
                splits=split, scores=collected, provenance=sorted(set(provenance))
            )
    atomic(root / "evaluation" / "bundle.json", bundle)
    status = dict(
        planned=planned,
        submitted=submitted,
        waiting=waiting,
        complete_categories=list(bundle["datasets"]),
        complete=len(bundle["datasets"]) == 4,
        commit=commit,
        time=time.time(),
    )
    atomic(root / "evaluation" / "status.json", status)
    return status


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--commit", required=True)
    p.add_argument("--enqueue", action="store_true")
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    if args.watch and not args.enqueue:
        p.error("--watch requires --enqueue")
    args.root.mkdir(exist_ok=True, parents=True)
    with (args.root / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(REPO / "task_queue.sqlite3")
        deadline = time.monotonic() + 24 * 3600
        while True:
            status = cycle(queue, args.root, args.commit, args.enqueue)
            print(json.dumps(status), flush=True)
            if not args.watch or status["complete"]:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Evaluation continuation exceeded 24 hours")
            time.sleep(30)


if __name__ == "__main__":
    main()
