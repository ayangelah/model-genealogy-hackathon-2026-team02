# ruff: noqa: E501
"""Freeze old responses, cached NLL provenance, and label-independent splits."""

import json
from collections import Counter

from common import (
    ARTIFACTS,
    BASE,
    REPO,
    SOURCE,
    STUDENTS,
    TEACHERS,
    atomic,
    digest,
    rows,
    split_prompts,
)


def main():
    responses = REPO / "outputs/reference_nll/responses.jsonl"
    pairs = REPO / "outputs/reference_nll/corrected9/pairs.jsonl"
    reference = REPO / "outputs/reference_nll/recovered/scores/ref-gemma-4-12B-it.jsonl"
    data = rows(responses)
    ids = sorted({r["prompt_id"] for r in data})
    expected = {(t, p) for t in TEACHERS for p in ids}
    assert (
        len(data) == 1600 and {(r["teacher"], r["prompt_id"]) for r in data} == expected
    )
    assert len({r["prompt"].strip() for r in data}) == 200
    for r in data:
        assert digest(r["response"].encode()) == r["response_sha256"]
        assert digest(r["prompt"].encode()) == r["prompt_id"]
    selected = [r for r in rows(pairs) if r["student"] in STUDENTS]
    assert len(selected) == 4800
    assert Counter(r["student"] for r in selected) == dict.fromkeys(STUDENTS, 1600)
    for r in selected:
        assert all(r["reference_model"][k] == v for k, v in BASE.items())
    assert len(rows(reference)) == 1600
    splits = split_prompts(ids)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    target = ARTIFACTS / "public_pairs.jsonl"
    content = "".join(json.dumps(r) + "\n" for r in selected)
    if target.exists() and target.read_text() != content:
        raise ValueError("Refusing to replace different frozen public pairs")
    target.write_text(content)
    config = dict(
        base=BASE,
        students=STUDENTS,
        teachers=TEACHERS,
        dataset="old OMI-2, first 200 unique source problems",
        splits=splits,
        seed=20261205,
        response_limit=2048,
        rank=16,
        alpha=32,
        dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        epochs=3,
        effective_batch=16,
        microbatch=1,
        learning_rate=1e-4,
        optimizer="AdamW",
        weight_decay=0.0,
        max_grad_norm=1.0,
        schedule="constant",
        precision="BF16 backbone, FP32 adapter parameters",
        activation_checkpointing=dict(backbone=False, head=False),
        response_sha256=digest(responses.read_bytes()),
        reference_scores_sha256=digest(reference.read_bytes()),
        public_pairs_sha256=digest(target.read_bytes()),
        public_pairs_source_sha256=digest(pairs.read_bytes()),
        dependencies=dict(peft="0.22.0"),
        analysis=dict(
            primary="NNLS on calibration mean fingerprint; fixed weights evaluated on test",
            bootstrap=1000,
            sparse_l1_fraction=0.01,
        ),
        caveats=[
            "Public labels were already exposed in earlier experiments; no claim of blind discovery.",
            "One seed, one training recipe; coefficients are effective influence, not data proportions.",
            "Only math probes; no cross-domain attribution claim.",
            "Equal examples/steps and response cap; actual supervised token counts differ by teacher.",
        ],
    )
    path = SOURCE / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Frozen config differs")
    atomic(path, config)
    print(
        json.dumps(
            dict(training=128, calibration=32, test=40, students=STUDENTS, teachers=8)
        )
    )


if __name__ == "__main__":
    main()
