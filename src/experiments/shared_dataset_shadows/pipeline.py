"""CPU-only training -> matched-probe scoring through the shared queue."""

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.omi2_single_teacher.common import TEACHERS, atomic, rows
from experiments.shared_dataset_shadows.common import (
    BASELINE,
    DATASETS,
    REPO,
    ROOT,
    SHARED,
    digest,
    freeze,
    normalized,
    select_prompts,
)
from genealogy.task_queue import Queue


def task_result(task):
    return json.loads((Path(task["output_dir"]) / "result.json").read_text())


def cycle(q, root, commit, enqueue):
    with q.connect() as db:
        all_tasks = [dict(r) for r in db.execute("select * from tasks")]
    for t in all_tasks:
        t["job"] = json.loads(t["config"])
    own = [
        t
        for t in all_tasks
        if t["job"].get("experiment_root") == str(root)
        or t["job"].get("parent_experiment_root") == str(root)
    ]
    superseded = {t["job"].get("supersedes_task_id") for t in own}
    own = [t for t in own if t["id"] not in superseded]
    deferred = [
        t
        for t in own
        if (t.get("error") or "").startswith("Deferred pending category report:")
    ]
    own = [t for t in own if t not in deferred]
    gate_path = root / "category_gate.json"
    released = (
        set(json.loads(gate_path.read_text())["released"])
        if gate_path.exists()
        else set(DATASETS)
    )
    old = [
        t
        for t in all_tasks
        if t["job"].get("experiment_root") == str(BASELINE)
        and t["job"].get("stage") == "train"
        and t["status"] == "succeeded"
    ]
    template = dict(old[0]["job"])
    baseline_bundle = json.loads((BASELINE / "evaluation/bundle.json").read_text())
    assert set(baseline_bundle["datasets"]) == set(DATASETS.values())
    forbidden = {
        normalized(r["prompt"])
        for ds in DATASETS.values()
        for r in rows(BASELINE / "evaluation" / ds / "responses.jsonl")
    }
    manifest = json.loads((SHARED / "manifest.json").read_text())
    definitions = {r["dataset"]: r for r in manifest["datasets"]}
    waiting = []
    submitted = []
    planned = []
    bundle = {"datasets": {}}
    provenance = {}

    def find(stage, ds, teacher=None):
        found = [
            t
            for t in own
            if t["job"].get("stage") == stage
            and t["job"].get("variant") == ds
            and t["job"].get("teacher") == teacher
        ]
        if len(found) > 1:
            raise ValueError("Ambiguous task " + str((stage, ds, teacher)))
        return found[0] if found else None

    def submit(job, script):
        held = [
            t
            for t in deferred
            if t["job"].get("stage") == job["stage"]
            and t["job"].get("variant") == job["variant"]
            and t["job"].get("teacher") == job.get("teacher")
        ]
        if held:
            job = dict(
                job,
                supersedes_task_id=held[-1]["id"],
                repair_reason="Released deferred category under updated user scheduling preference",
            )
        priority_file = root / "category_priorities.json"
        if priority_file.exists():
            priorities = json.loads(priority_file.read_text())
            if job["variant"] in priorities:
                job = dict(
                    job,
                    experiment_root=str(
                        root / job["variant"] / "scoring"
                        if job["stage"] == "score"
                        else root / job["variant"]
                    ),
                    parent_experiment_root=str(root),
                )
        if enqueue and job["stage"] == "score" and priority_file.exists():
            q.set_experiment_priority(
                job["experiment_root"],
                max(priorities.values()) + priorities[job["variant"]],
                "Prioritize available category scoring over remaining training",
            )
        planned.append(job["name"])
        if not enqueue:
            return
        task_id = q.enqueue(
            REPO,
            commit,
            script,
            job,
            [str(REPO / ".venv/bin/python")],
            "clayjonesthomas",
        )
        receipt = dict(
            id=task_id,
            name=job["name"],
            stage=job["stage"],
            variant=job["variant"],
            teacher=job.get("teacher"),
            commit=commit,
        )
        with (root / "receipts.jsonl").open("a") as f:
            f.write(json.dumps(receipt) + "\n")
            f.flush()
            os.fsync(f.fileno())
        submitted.append(receipt)

    for ds, probe in DATASETS.items():
        if ds not in released:
            waiting.append(
                dict(dataset=ds, stage="held until previous category results delivered")
            )
            continue
        prompts = rows(SHARED / "prompts" / (ds + ".jsonl"))
        selected = select_prompts(prompts, forbidden)
        splitpath = root / "inputs" / ds / "selection.json"
        selection = dict(
            train=selected,
            probe_dataset=probe,
            heldout=baseline_bundle["datasets"][probe]["splits"],
            source=definitions[ds],
            seed=20261205,
        )
        if splitpath.exists():
            assert json.loads(splitpath.read_text()) == selection
        else:
            atomic(splitpath, selection)
        raw = (SHARED / (ds + ".jsonl")).read_bytes()
        generated = [json.loads(x) for x in raw[: raw.rfind(b"\n") + 1].splitlines()]
        available = {}
        expected_prompts = {r["prompt_id"]: r["prompt"] for r in prompts}
        for row in generated:
            key = (row["teacher"], row["prompt_id"])
            if key in available:
                raise ValueError("Duplicate response")
            assert (
                row["dataset"] == ds
                and row["prompt"] == expected_prompts[row["prompt_id"]]
            )
            assert digest(row["response"].encode()) == row["response_sha256"]
            available[key] = row
        missing = {t: sum((t, p) not in available for p in selected) for t in TEACHERS}
        if all(missing.values()):
            waiting.append(dict(dataset=ds, stage="inputs", missing=missing))
            continue
        job = dict(
            template,
            experiment_root=str(root),
            variant=ds,
            dataset=ds,
            splits=dict(train=selected, calibration=[], test=[]),
            activation_checkpointing=dict(backbone=False, head=False),
            epochs=3,
            microbatch=1,
            effective_batch=16,
            estimated_runtime_seconds=300,
            pilot_skipped="User explicitly requested no pilots; direct training",
        )
        for k in ["pilot_task_id", "pilot_evidence", "scientific_config_sha256"]:
            job.pop(k, None)
        complete_scores = {}
        score_tasks = []
        for teacher in TEACHERS:
            if missing[teacher] and teacher != "muse":
                waiting.append(
                    dict(
                        dataset=ds,
                        teacher=teacher,
                        stage="inputs",
                        missing=missing[teacher],
                    )
                )
                continue
            training = find("train", ds, teacher)
            if not training:
                train_rows = [
                    available[teacher, p] for p in selected if (teacher, p) in available
                ]
                if teacher == "muse":
                    path = root / "inputs" / ds / "muse.jsonl"
                    if path.exists():
                        train_rows = rows(path)
                    else:
                        allowed = {
                            r["prompt_id"]
                            for r in prompts
                            if r["sample_index"] < 100
                            and normalized(r["prompt"]) not in forbidden
                        }
                        train_rows = [
                            r
                            for (t, p), r in sorted(available.items())
                            if t == teacher and p in allowed
                        ]
                    assert 1 <= len(train_rows) <= 100

                path = root / "inputs" / ds / (teacher + ".jsonl")
                train_sha = freeze(path, train_rows)
                cfg = dict(
                    job,
                    stage="train",
                    name="sharedsh-" + ds + "-" + teacher,
                    teacher=teacher,
                    responses=str(path),
                    response_sha256=train_sha,
                    estimated_runtime_seconds=300,
                )
                if teacher == "muse":
                    cfg.update(
                        training_examples=len(train_rows),
                        target_steps=15,
                        splits=dict(
                            train=[r["prompt_id"] for r in train_rows],
                            calibration=[],
                            test=[],
                        ),
                        data_exception=(
                            "User requested available Muse responses; "
                            "repeat to match 15 updates / 240 presentations"
                        ),
                    )
                cfg["scientific_config_sha256"] = digest(
                    json.dumps(cfg, sort_keys=True).encode()
                )
                submit(cfg, "src/experiments/category_shadows/train.py")
                continue
            if training["status"] != "succeeded":
                waiting.append(
                    dict(
                        dataset=ds,
                        teacher=teacher,
                        stage="train",
                        status=training["status"],
                        task_id=training["id"],
                    )
                )
                continue
            result = task_result(training)
            assert result["steps"] == 15 and result["teacher"] == teacher
            scoring = find("score", ds, teacher)
            if scoring:
                if scoring["status"] != "succeeded":
                    waiting.append(
                        dict(
                            dataset=ds,
                            teacher=teacher,
                            stage="score",
                            status=scoring["status"],
                            task_id=scoring["id"],
                        )
                    )
                    continue
                file = Path(scoring["output_dir"]) / "scores.jsonl"
                assert (
                    digest(file.read_bytes()) == task_result(scoring)["scores_sha256"]
                )
                complete_scores["shadow-" + teacher] = rows(file)
                score_tasks.append(scoring["id"])
                continue
            evaluation = BASELINE / "evaluation" / probe / "responses.jsonl"
            eval_rows = rows(evaluation)
            adapter = Path(training["output_dir"]) / "adapter"
            hashes = {
                p.name: digest(p.read_bytes())
                for p in sorted(adapter.iterdir())
                if p.is_file()
            }
            assert (
                "adapter_model.safetensors" in hashes
                and "adapter_config.json" in hashes
            )
            spec = json.loads(
                (
                    Path(__file__).resolve().parents[1]
                    / "reference_nll/configs/ref-gemma-4-12B-it.json"
                ).read_text()
            )
            cfg = dict(
                job,
                stage="score",
                name="sharednll-" + ds + "-" + teacher,
                teacher=teacher,
                dataset=probe,
                training_dataset=ds,
                model_name="shadow-" + teacher,
                model=spec["model"],
                tokenizer=spec["tokenizer"],
                responses=str(evaluation),
                responses_sha256=digest(evaluation.read_bytes()),
                expected_records=[
                    [r["dataset"], r["teacher"], r["prompt_id"]] for r in eval_rows
                ],
                adapter=str(adapter),
                adapter_hashes=hashes,
                training_task_id=training["id"],
                estimated_runtime_seconds=150,
            )
            submit(cfg, "src/experiments/category_shadows/score.py")
        if len(complete_scores) == 8:
            control = baseline_bundle["datasets"][probe]
            reference = {
                name: value
                for name, value in control["scores"].items()
                if not name.startswith("shadow-")
            }
            bundle["datasets"][probe] = dict(
                splits=control["splits"],
                scores={**reference, **complete_scores},
                provenance=control["provenance"] + score_tasks,
            )
            provenance[probe] = dict(
                training_dataset=ds,
                shared_source=definitions[ds],
                train_prompt_ids=selected,
                scoring_tasks=score_tasks,
                pilot_skipped=True,
            )
    atomic(root / "bundle.json", bundle)
    atomic(root / "provenance.json", provenance)
    status = dict(
        time=time.time(),
        commit=commit,
        planned=planned,
        submitted=submitted,
        waiting=waiting,
        complete_categories=list(bundle["datasets"]),
        complete=len(bundle["datasets"]) == 4,
    )
    atomic(root / "status.json", status)
    return status


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--commit", required=True)
    p.add_argument("--enqueue", action="store_true")
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        deadline = time.monotonic() + 24 * 3600
        while True:
            status = cycle(q, args.root, args.commit, args.enqueue)
            print(json.dumps(status), flush=True)
            if status["complete"] or not args.watch:
                return
            if time.monotonic() > deadline:
                raise TimeoutError("24-hour handoff limit")
            time.sleep(30)


if __name__ == "__main__":
    main()
