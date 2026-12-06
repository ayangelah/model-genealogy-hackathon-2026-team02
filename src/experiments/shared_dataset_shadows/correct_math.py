"""Math-only correction: disjoint algebra probes, API generation, queued scoring."""

import argparse
import fcntl
import importlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import PUBLIC, TEACHERS, evaluate
from experiments.category_shadows.pipeline import completed_rows
from experiments.omi2_single_teacher.common import atomic, digest, rows
from experiments.shared_dataset_shadows.common import (
    REPO,
    ROOT,
    SHARED,
    freeze,
    normalized,
)
from genealogy.task_queue import Queue

CORRECTED = ROOT / "math-same-dataset-v2"
SOURCE = Path(__file__).resolve().parent


def select_heldout(prompts, training_rows):
    forbidden = {normalized(r["prompt"]) for r in training_rows}
    forbidden_ids = {r["prompt_id"] for r in training_rows}
    eligible = []
    seen = set()
    for r in sorted(prompts, key=lambda r: r["sample_index"]):
        text = normalized(r["prompt"])
        if (
            r["sample_index"] >= 100
            and r["prompt_id"] not in forbidden_ids
            and text not in forbidden
            and text not in seen
        ):
            eligible.append(r)
            seen.add(text)
    random.Random(20261205).shuffle(eligible)
    if len(eligible) < 40:
        raise ValueError("Insufficient disjoint algebra prompts")
    return eligible[:40]


def training_tasks(q):
    with q.connect() as db:
        tasks = [dict(r) for r in db.execute("select * from tasks")]
    selected = {}
    for t in tasks:
        c = json.loads(t["config"])
        if (
            (
                c.get("experiment_root") == str(ROOT)
                or c.get("parent_experiment_root") == str(ROOT)
            )
            and c.get("stage") == "train"
            and c.get("dataset") == "math_algebra"
            and t["status"] == "succeeded"
        ):
            if c["teacher"] in selected:
                raise ValueError("Duplicate successful math training")
            result = json.loads((Path(t["output_dir"]) / "result.json").read_text())
            assert result["steps"] == 15 and result["dataset"] == "math_algebra"
            t["job"] = c
            selected[c["teacher"]] = t
    assert set(selected) == set(TEACHERS)
    return selected


def prepare(root, trained):
    training = []
    for t in trained.values():
        c = t["job"]
        assert digest(Path(c["responses"]).read_bytes()) == c["response_sha256"]
        training.extend(rows(c["responses"]))
    probes = select_heldout(rows(SHARED / "prompts/math_algebra.jsonl"), training)
    path = root / "probes/math_algebra.jsonl"
    sha = freeze(path, probes)
    manifest = [dict(dataset="math_algebra", category="math", prompts=40, sha256=sha)]
    if (root / "probes/manifest.json").exists():
        assert json.loads((root / "probes/manifest.json").read_text()) == manifest
    atomic(root / "probes/manifest.json", manifest)
    split = dict(
        calibration=[r["prompt_id"] for r in probes[:20]],
        test=[r["prompt_id"] for r in probes[20:]],
    )
    atomic(root / "splits.json", split)
    atomic(
        root / "training_provenance.json",
        {
            t: dict(
                task_id=v["id"],
                commit=v["commit_sha"],
                unique_examples=len(rows(v["job"]["responses"])),
            )
            for t, v in trained.items()
        },
    )
    # Only exact matching prompt/response records can be reused. The shared
    # generator remains paused; this run owns a separate fixed 40-prompt set.
    available = {
        (r["teacher"], r["prompt_id"]): r for r in rows(SHARED / "math_algebra.jsonl")
    }
    reused = [
        available[t, p["prompt_id"]]
        for p in probes
        for t in TEACHERS
        if (t, p["prompt_id"]) in available
    ]
    if not (root / "generation/responses.jsonl").exists():
        freeze(root / "generation/responses.jsonl", reused)
        freeze(root / "generation/math_algebra.jsonl", reused)
    return probes, split


def cycle(
    q,
    root,
    trained,
    commit,
    split,
    dataset="math_algebra",
    reference=None,
    name_prefix=None,
):
    responses = rows(root / "generation/responses.jsonl")
    expected = {(t, p) for t in TEACHERS for p in split["calibration"] + split["test"]}
    assert (
        len(responses) == 320
        and {(r["teacher"], r["prompt_id"]) for r in responses} == expected
    )
    assert all(r["dataset"] == dataset for r in responses)
    responses.sort(key=lambda r: (r["prompt_id"], r["teacher"]))
    source = root / "evaluation/responses.jsonl"
    sha = freeze(source, responses)
    with q.connect() as db:
        tasks = [
            dict(t)
            for t in db.execute("select * from tasks")
            if json.loads(t["config"]).get("experiment_root") == str(root)
            and json.loads(t["config"]).get("stage") == "score"
        ]
    configs = SOURCE.parent / "reference_nll/configs"
    specs = {
        name: json.loads((configs / (name + ".json")).read_text())
        for name in ["ref-gemma-4-12B-it", *PUBLIC]
    }
    base = specs.pop("ref-gemma-4-12B-it")
    models = {"base": base, **specs, **{"shadow-" + t: base for t in TEACHERS}}
    scores, waiting, submitted, provenance = {}, [], [], []
    template = next(iter(trained.values()))["job"]
    for name, spec in models.items():
        if reference is not None and not name.startswith("shadow-"):
            cached = reference["scores"][name]
            by_key = {(r["teacher"], r["prompt_id"]): r for r in cached}
            assert len(cached) == len(by_key) == len(responses)
            for r in responses:
                old = by_key[r["teacher"], r["prompt_id"]]
                assert old["response_sha256"] == r["response_sha256"]
                assert old["dataset"] == dataset
                for key in ["model", "tokenizer"]:
                    assert all(
                        old[key][field] == spec[key][field]
                        for field in ["repo", "revision"]
                    )
            scores[name] = cached
            provenance.extend(reference["provenance"])
            continue
        found = [t for t in tasks if json.loads(t["config"])["model_name"] == name]
        assert len(found) <= 1
        if found:
            t = found[0]
            if t["status"] == "succeeded":
                scores[name] = completed_rows(t)
                provenance.append(t["id"])
            else:
                waiting.append(dict(model=name, status=t["status"], id=t["id"]))
            continue
        cfg = dict(
            experiment_root=str(root),
            stage="score",
            dataset=dataset,
            training_dataset=template["dataset"],
            name=(name_prefix or "mathfix-" + dataset) + "-" + name,
            model_name=name,
            model=spec["model"],
            tokenizer=spec["tokenizer"],
            gpu_count=1,
            responses=str(source),
            responses_sha256=sha,
            expected_records=[
                [r["dataset"], r["teacher"], r["prompt_id"]] for r in responses
            ],
            activation_checkpointing=dict(backbone=False, head=False),
            estimated_runtime_seconds=240,
        )
        for key in [
            "activation_policy_file",
            "activation_policy_sha256",
            "dependencies_path",
        ]:
            cfg[key] = template[key]
        if name.startswith("shadow-"):
            teacher = name.removeprefix("shadow-")
            t = trained[teacher]
            adapter = Path(t["output_dir"]) / "adapter"
            hashes = {
                p.name: digest(p.read_bytes()) for p in adapter.iterdir() if p.is_file()
            }
            assert (
                "adapter_model.safetensors" in hashes
                and "adapter_config.json" in hashes
            )
            cfg.update(
                adapter=str(adapter),
                adapter_hashes=hashes,
                training_task_id=t["id"],
                teacher=teacher,
            )
        task_id = q.enqueue(
            REPO,
            commit,
            "src/experiments/category_shadows/score.py",
            cfg,
            [str(REPO / ".venv/bin/python")],
            "clayjonesthomas",
        )
        receipt = dict(id=task_id, name=cfg["name"], commit=commit)
        with (root / "receipts.jsonl").open("a") as f:
            f.write(json.dumps(receipt) + "\n")
        submitted.append(receipt)
    complete = len(scores) == 12
    if complete:
        bundle = dict(
            datasets={dataset: dict(splits=split, scores=scores, provenance=provenance)}
        )
        atomic(root / "bundle.json", bundle)
        atomic(root / "attribution.json", evaluate(bundle))
    status = dict(
        complete=complete,
        completed_models=list(scores),
        waiting=waiting,
        submitted=submitted,
        time=time.time(),
    )
    atomic(root / "status.json", status)
    print(json.dumps(status), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True)
    parser.add_argument("--shared-only", action="store_true")
    args = parser.parse_args()
    CORRECTED.mkdir(parents=True, exist_ok=True)
    with (CORRECTED / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        trained = training_tasks(q)
        _, split = prepare(CORRECTED, trained)
        existing = rows(CORRECTED / "generation/responses.jsonl")
        expected = {
            (t, p) for t in TEACHERS for p in split["calibration"] + split["test"]
        }
        complete_inputs = (
            len(existing) == 320
            and {(r["teacher"], r["prompt_id"]) for r in existing} == expected
        )
        if not complete_inputs:
            if args.shared_only:
                raise RuntimeError(
                    "Shared evaluation coverage incomplete; no API requests made"
                )
            sys.path.insert(0, str(SOURCE.parent / "dataset_reference_nll"))
            generator = importlib.import_module("generate")
            if not generator.generate(
                CORRECTED,
                workers=64,
                datasets={"math_algebra": "math"},
                limit=40,
                balanced=True,
            ):
                raise RuntimeError(
                    "Generation incomplete; inspect durable receipts before retry"
                )
        with q.connect() as db:
            priority = (
                max(
                    [0]
                    + [
                        r[0]
                        for r in db.execute(
                            "select priority from experiment_priorities"
                        )
                    ]
                )
                + 1
            )
        q.set_experiment_priority(
            str(CORRECTED),
            priority,
            "User requested corrected algebra evaluation alongside GSM8K",
        )
        deadline = time.monotonic() + 6 * 3600
        while not cycle(q, CORRECTED, trained, args.commit, split):
            if time.monotonic() > deadline:
                raise TimeoutError("Math correction exceeded six hours")
            time.sleep(20)


if __name__ == "__main__":
    main()
