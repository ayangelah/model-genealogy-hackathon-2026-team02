"""Freeze every dataset ranking before opening any answer key, then evaluate."""

import json
import time
from collections import defaultdict
from pathlib import Path

from common import DATASETS, TEACHERS, atomic, digest, module, read_rows


def paired_ranking(student_id, student_rows, reference_rows, prompt_ids):
    expected = {(teacher, pid) for teacher in TEACHERS for pid in prompt_ids}
    student = {(r["teacher"], r["prompt_id"]): r for r in student_rows}
    reference = {(r["teacher"], r["prompt_id"]): r for r in reference_rows}
    if len(student_rows) != len(student) or len(reference_rows) != len(reference):
        raise ValueError("Duplicate scores")
    if set(student) != expected or set(reference) != expected:
        raise ValueError("Missing/unexpected paired scores")
    pairs = []
    for key in sorted(expected):
        s, r = student[key], reference[key]
        for field in (
            "input_ids_sha256",
            "response_ids_sha256",
            "response_sha256",
            "tokenizer",
            "response_tokens",
        ):
            if s[field] != r[field]:
                raise ValueError("Pair disagrees on " + field)
        pairs.append(
            dict(
                student=student_id,
                teacher=key[0],
                prompt_id=key[1],
                student_nll=s["nll"],
                reference_nll=r["nll"],
                response_tokens=s["response_tokens"],
            )
        )
    return module("score").aggregate(pairs, [student_id], list(TEACHERS), prompt_ids)[
        student_id
    ]


def evaluate_ranking(rows, positive, any_positive):
    top = [
        r["teacher"]
        for r in rows
        if abs(r["mean_nll_drop"] - rows[0]["mean_nll_drop"]) <= 1e-8
    ]
    unique = len(top) == 1
    pos_scores = [r["mean_nll_drop"] for r in rows if r["teacher"] in positive]
    neg_scores = [r["mean_nll_drop"] for r in rows if r["teacher"] not in positive]
    auc = (
        (
            sum((p > n) + 0.5 * (p == n) for p in pos_scores for n in neg_scores)
            / (len(pos_scores) * len(neg_scores))
        )
        if pos_scores and neg_scores
        else None
    )
    return dict(
        positive_teachers=sorted(positive),
        any_positive_teachers=sorted(any_positive),
        no_teacher_in_category=not positive,
        no_teacher_anywhere=not any_positive,
        top_teachers=top,
        unique_top=unique,
        category_top1_hit=top[0] in positive if unique and positive else None,
        any_top1_hit=top[0] in any_positive if unique and any_positive else None,
        best_positive_rank=next(
            (i + 1 for i, r in enumerate(rows) if r["teacher"] in positive), None
        ),
        category_auroc=auc,
        chance_top1=len(positive) / len(rows),
        top_margin=rows[0]["mean_nll_drop"] - rows[1]["mean_nll_drop"],
    )


def finish(root, tasks, configs):
    root = Path(root)
    results = root / "results"
    results.mkdir(exist_ok=True)
    frozen_path = results / "rankings.frozen.json"
    if frozen_path.exists():
        raise FileExistsError("Frozen results already exist; will not replace")
    outputs = defaultdict(list)
    source_hashes = {}
    for task in tasks:
        cfg = json.loads(task["config"])
        source = Path(task["output_dir"]) / "scores.jsonl"
        result = json.loads((Path(task["output_dir"]) / "result.json").read_text())
        assert digest(source.read_bytes()) == result["scores_sha256"]
        source_hashes[str(source)] = result["scores_sha256"]
        scored = read_rows(source)
        for row in scored:
            outputs[row["dataset"], cfg["model_name"]].append(row)
    rankings = {}
    students = [
        name for name, c in configs.items() if c["model"]["repo"].startswith("henryac/")
    ]
    assert len(students) == 9 and len(configs) == 13
    for dataset in DATASETS:
        pids = [
            r["prompt_id"] for r in read_rows(root / "probes" / (dataset + ".jsonl"))
        ]
        ranks = {}
        refs = {
            name: outputs[dataset, name] for name in configs if name.startswith("ref-")
        }
        for name in students:
            cfg = configs[name]
            ref_name = next(
                n
                for n, c in configs.items()
                if n.startswith("ref-")
                and c["model"]["repo"] == cfg["tokenizer"]["repo"]
            )
            ranks[cfg["model"]["repo"]] = paired_ranking(
                cfg["model"]["repo"],
                outputs[dataset, name],
                refs[ref_name],
                pids,
            )
        rankings[dataset] = ranks
    frozen = dict(
        rankings=rankings,
        categories=DATASETS,
        source_hashes=source_hashes,
        metric=(
            "mean(reference completion NLL - student completion NLL); "
            "equal prompt weights"
        ),
        prompts_per_dataset=len(pids),
        teachers=list(TEACHERS),
        answer_keys_read=False,
        scoring_tokens=2048,
        response="teacher reasoning followed by final answer",
    )
    atomic(frozen_path, frozen)
    frozen_hash = digest(frozen_path.read_bytes())
    frozen_at = time.time()
    atomic(
        results / "freeze_receipt.json",
        dict(
            rankings_sha256=frozen_hash,
            frozen_at=frozen_at,
            task_ids=[t["id"] for t in tasks],
        ),
    )
    # The first key-content read in this pipeline occurs only after all 72 lists exist.
    first_read = time.time()
    key_manifest = json.loads((root / "answer_keys/download_manifest.json").read_text())
    key_meta = {
        r["repo_id"]: r for r in key_manifest["files"] if r["file"] == "answer_key.json"
    }
    keys = {}
    for name in students:
        student = configs[name]["model"]["repo"]
        raw = (root / "answer_keys" / student / "answer_key.json").read_bytes()
        assert digest(raw) == key_meta[student]["sha256"]
        keys[student] = json.loads(raw)
    evaluation = {}
    summary = {}
    for dataset, ranks in rankings.items():
        category = DATASETS[dataset]
        evaluation[dataset] = {}
        for student, rows in ranks.items():
            gt = keys[student]["ground_truth"]
            positive = {t for t, amount in gt[category].items() if amount > 0}
            any_positive = {
                t
                for labels in gt.values()
                for t, amount in labels.items()
                if amount > 0
            }
            evaluation[dataset][student] = evaluate_ranking(
                rows, positive, any_positive
            )
        values = list(evaluation[dataset].values())
        eligible = [v for v in values if not v["no_teacher_in_category"]]
        aucs = [v["category_auroc"] for v in values if v["category_auroc"] is not None]
        summary[dataset] = dict(
            category=category,
            students=9,
            category_positive_students=len(eligible),
            unique_top_category_hits=sum(
                v["category_top1_hit"] is True for v in eligible
            ),
            tied_top_students=sum(not v["unique_top"] for v in values),
            mean_category_auroc=sum(aucs) / len(aucs) if aucs else None,
            no_teacher_in_category=sum(v["no_teacher_in_category"] for v in values),
            any_teacher_hits=sum(v["any_top1_hit"] is True for v in values),
        )
    assert digest(frozen_path.read_bytes()) == frozen_hash
    assert first_read >= frozen_at
    atomic(
        results / "evaluation.json",
        dict(
            summary=summary,
            students=evaluation,
            rankings_sha256=frozen_hash,
            frozen_at=frozen_at,
            first_key_read=first_read,
            answer_key_metadata=key_meta,
            caveat=(
                "Ranking scores are not calibrated probabilities; "
                "no-teacher cells have no positive teacher and are "
                "excluded from category top1/AUROC denominators. Tied "
                "tops are not unique hits."
            ),
        ),
    )
    atomic(
        root / "complete.json",
        dict(
            dataset_rankings=72,
            datasets=8,
            students=9,
            teacher_scores=576,
            paired_responses=sum(
                len(read_rows(root / "probes" / (d + ".jsonl"))) for d in DATASETS
            )
            * len(TEACHERS)
            * len(students),
            rankings_sha256=frozen_hash,
            finished_at=time.time(),
        ),
    )
