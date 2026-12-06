"""Reuse exact OMI2 scores, queue missing private/base scores, fit matched bases."""

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.category_shadows.analysis import (
    TEACHERS,
    fit,
    index_scores,
    paired_delta,
)
from experiments.category_shadows.pipeline import completed_rows
from experiments.category_shadows.score import encode
from experiments.omi2_single_teacher.common import atomic, digest, rows
from experiments.shared_dataset_shadows.common import (
    BASELINE,
    REPO,
    freeze,
)
from experiments.shared_dataset_shadows.common import (
    ROOT as SHADOW_ROOT,
)
from genealogy.task_queue import Queue

ROOT = Path("/home/team02/clay-math-base-shadows/2026-12-05-private-math-fits-v1")
SHADOW_SCORES = "/home/team02/clay-math-base-shadows/2026-12-05-algebra-omi2-scoring-v1"
SOURCE = Path(__file__).resolve().parent
REFS = {
    "ref-gemma-4-12B-it": "g12",
    "ref-gpt-oss-20b": "oss20",
    "ref-gemma-4-31B-it": "g31",
    "de732cc1b66d4e2388c9749966b3ca4f": "ap8",
    "ref-llama-3.1-70B-instruct": "l70",
}


def all_tasks(q):
    with q.connect() as db:
        ts = [dict(t) for t in db.execute("select * from tasks")]
    for t in ts:
        t["job"] = json.loads(t["config"])
    superseded = {t["job"].get("supersedes_task_id") for t in ts}
    return [t for t in ts if t["id"] not in superseded]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = "/home/team02/hf-cache"
    for k in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"]:
        os.environ.pop(k, None)
    with (ROOT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from transformers import AutoTokenizer

        q = Queue(REPO / "task_queue.sqlite3")
        q.set_experiment_priority(
            str(ROOT), 24, "User requested all private math fits and guesses"
        )
        private = json.loads(
            (SOURCE.parent / "dataset_reference_nll/private20_configs.json").read_text()
        )
        bases = {}
        for alias, name in [
            ("g12", "ref-gemma-4-12B-it"),
            ("oss20", "ref-gpt-oss-20b"),
        ]:
            bases[alias] = json.loads(
                (SOURCE.parent / "reference_nll/configs" / (name + ".json")).read_text()
            )
        ap = json.loads((SOURCE / "configs/ap8-large.json").read_text())["base"]
        bases["ap8"] = dict(
            model=ap, tokenizer={k: ap[k] for k in ["repo", "revision"]}
        )
        models = {
            "base-" + a: dict(s, base_alias=a, gpu_count=2 if a == "g31" else 1)
            for a, s in bases.items()
        }
        excluded = {}
        for name, c in private.items():
            alias = REFS[c["reference_name"]]
            if alias in {"ap8", "g31", "l70"}:
                excluded[name] = "Excluded by user: keep only Gemma12 and GPT-OSS"
                continue
            c = dict(
                c,
                model=dict(c["model"]),
                tokenizer=bases[alias]["tokenizer"],
                base_alias=alias,
            )
            if alias == "ap8":
                c["model"].update(
                    model_class="Apertus1p5TextForCausalLM", multimodal=False
                )
            models[name] = c
        atomic(ROOT / "models.json", models)
        source = BASELINE / "evaluation/omi2/responses.jsonl"
        responses = rows(source)
        source = ROOT / "responses.jsonl"
        freeze(source, responses)
        control = json.loads((BASELINE / "evaluation/bundle.json").read_text())[
            "datasets"
        ]["omi2"]
        split = control["splits"]
        atomic(ROOT / "splits.json", split)
        keys = [(t, p) for p in split["calibration"] + split["test"] for t in TEACHERS]
        response_map = {(r["teacher"], r["prompt_id"]): r for r in responses}
        signatures = {}
        for alias, spec in bases.items():
            tok = AutoTokenizer.from_pretrained(
                spec["tokenizer"]["repo"],
                revision=spec["tokenizer"]["revision"],
                local_files_only=True,
            )
            signatures[alias] = {}
            for r in responses:
                x, y, _ = encode(
                    tok, r["prompt"], r["response"], gptoss=alias == "oss20"
                )
                signatures[alias][r["teacher"], r["prompt_id"]] = (
                    digest(json.dumps(x).encode()),
                    digest(json.dumps(y).encode()),
                    len(y),
                )
        ts = all_tasks(q)
        template = next(
            t["job"] for t in ts if t["job"].get("experiment_root") == SHADOW_SCORES
        )
        caches = {name: {} for name in models}
        cache_sources = {name: set() for name in models}
        by_model = {
            (s["model"]["repo"], s["model"]["revision"]): name
            for name, s in models.items()
        }
        for task in ts:
            c = task["job"]
            model = c.get("model", {})
            name = by_model.get((model.get("repo"), model.get("revision")))
            if (
                name is None
                or task["status"] != "succeeded"
                or c.get("adapter")
                or not task["output_dir"]
            ):
                continue
            out = Path(task["output_dir"])
            if (
                not (out / "scores.jsonl").exists()
                or not (out / "result.json").exists()
            ):
                continue
            result = json.loads((out / "result.json").read_text())
            if "scores_sha256" not in result:
                continue
            for r in completed_rows(task):
                k = (r.get("teacher"), r.get("prompt_id"))
                if r.get("dataset") != "omi2" or k not in response_map:
                    continue
                if r.get("response_sha256") != response_map[k]["response_sha256"]:
                    continue
                if (
                    r.get("input_ids_sha256"),
                    r.get("response_ids_sha256"),
                    r.get("response_tokens"),
                ) != signatures[models[name]["base_alias"]][k]:
                    continue
                if any(
                    r["model"][field] != models[name]["model"][field]
                    for field in ["repo", "revision"]
                ):
                    continue
                if k in caches[name] and abs(caches[name][k]["nll"] - r["nll"]) > 0.002:
                    raise ValueError("Conflicting exact cache")
                caches[name][k] = r
                cache_sources[name].add(task["id"])
        submitted = []
        for name, spec in models.items():
            frozen = ROOT / "cache" / (name + ".jsonl")
            if frozen.exists():
                caches[name] = {(r["teacher"], r["prompt_id"]): r for r in rows(frozen)}
            else:
                freeze(frozen, list(caches[name].values()))
            missing = [
                r
                for r in responses
                if (r["teacher"], r["prompt_id"]) not in caches[name]
            ]
            existing = [
                t
                for t in ts
                if t["job"].get("experiment_root") == str(ROOT)
                and t["job"].get("model_name") == name
            ]
            if not missing or existing:
                continue
            path = ROOT / "missing" / (name + ".jsonl")
            subsha = freeze(path, missing)
            cfg = dict(
                experiment_root=str(ROOT),
                name="privmath-omi2-" + name,
                stage="score",
                dataset="omi2",
                model_name=name,
                base_alias=spec["base_alias"],
                model=spec["model"],
                tokenizer=spec["tokenizer"],
                gpu_count=spec["gpu_count"],
                responses=str(path),
                responses_sha256=subsha,
                expected_records=[
                    [r["dataset"], r["teacher"], r["prompt_id"]] for r in missing
                ],
                activation_checkpointing=dict(backbone=False, head=False),
                estimated_runtime_seconds=900 if spec["gpu_count"] == 2 else 300,
            )
            for k in [
                "activation_policy_file",
                "activation_policy_sha256",
                "dependencies_path",
            ]:
                cfg[k] = template[k]
            tid = q.enqueue(
                REPO,
                args.commit,
                "src/experiments/category_shadows/score.py",
                cfg,
                [str(REPO / ".venv/bin/python")],
                "clayjonesthomas",
            )
            submitted.append(dict(id=tid, name=cfg["name"], missing=len(missing)))
        atomic(
            ROOT / "cache_provenance.json",
            {
                name: dict(
                    reused=len(caches[name]), sources=sorted(cache_sources[name])
                )
                for name in models
            },
        )
        atomic(ROOT / "launch_receipts.json", submitted)
        deadline = time.monotonic() + 12 * 3600
        while True:
            ts = all_tasks(q)
            scored = {}
            shadows = {a: {} for a in bases}
            waiting = {}
            for name in models:
                available = dict(caches[name])
                own = [
                    t
                    for t in ts
                    if t["job"].get("experiment_root") == str(ROOT)
                    and t["job"].get("model_name") == name
                ]
                assert len(own) <= 1
                if own and own[0]["status"] == "succeeded":
                    available.update(
                        {
                            (r["teacher"], r["prompt_id"]): r
                            for r in completed_rows(own[0])
                        }
                    )
                if len(available) == 320:
                    scored[name] = index_scores(list(available.values()), set(keys))
                else:
                    waiting[name] = dict(
                        remaining=320 - len(available),
                        status=own[0]["status"] if own else "missing",
                    )
            for t in ts:
                c = t["job"]
                if t["status"] != "succeeded" or not c.get("adapter"):
                    continue
                if c.get("experiment_root") == SHADOW_SCORES:
                    alias = c["base_alias"]
                elif (
                    (
                        c.get("parent_experiment_root") == str(SHADOW_ROOT)
                        or c.get("experiment_root") == str(SHADOW_ROOT)
                    )
                    and c.get("training_dataset") == "math_algebra"
                    and c.get("dataset") == "omi2"
                ):
                    alias = "g12"
                else:
                    continue
                if alias not in shadows:
                    continue
                if c["teacher"] in shadows[alias]:
                    raise ValueError("Ambiguous shadow scores")
                shadows[alias][c["teacher"]] = index_scores(
                    completed_rows(t), set(keys)
                )
            fits = {}
            guesses = {}
            blocked = dict(excluded)
            for name, spec in models.items():
                if name.startswith("base-"):
                    continue
                alias = spec["base_alias"]
                base = scored.get("base-" + alias)
                if len(shadows[alias]) != 8:
                    blocked[name] = "Missing shadows: " + ",".join(
                        t for t in TEACHERS if t not in shadows[alias]
                    )
                    continue
                if base is None or name not in scored:
                    blocked[name] = "Waiting on base/student OMI2 scores"
                    continue
                matrix = np.stack(
                    [
                        paired_delta(base, shadows[alias][t], keys).reshape(40, 8)
                        for t in TEACHERS
                    ],
                    axis=2,
                )
                delta = paired_delta(base, scored[name], keys).reshape(40, 8)
                a, at = matrix[:20].mean(0), matrix[20:].mean(0)
                b, bt = delta[:20].mean(0), delta[20:].mean(0)
                methods = {}
                for method in ["sparse", "nnls", "nearest"]:
                    w = fit(a, b, method)
                    predicted = None if w.max() < 1e-8 else TEACHERS[int(w.argmax())]
                    methods[method] = dict(
                        predicted=predicted,
                        weights=dict(zip(TEACHERS, w.tolist())),
                        calibration_rmse=float(np.sqrt(np.mean((a @ w - b) ** 2))),
                        test_rmse=float(np.sqrt(np.mean((at @ w - bt) ** 2))),
                    )
                fits[name] = dict(base=alias, methods=methods)
                top = methods["sparse"]["predicted"]
                guesses["henryac/" + name] = {"math": {} if top is None else {top: 1.0}}
            atomic(ROOT / "fits.json", fits)
            atomic(ROOT / "math_guesses.json", guesses)
            status = dict(
                ready=len(fits),
                total=len(private),
                blocked=blocked,
                scoring_waiting=waiting,
                shadow_counts={a: len(v) for a, v in shadows.items()},
                complete=len(fits) == len(private) - len(excluded),
                included=len(private) - len(excluded),
            )
            atomic(ROOT / "status.json", status)
            print(json.dumps(status), flush=True)
            if status["complete"] or time.monotonic() > deadline:
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
