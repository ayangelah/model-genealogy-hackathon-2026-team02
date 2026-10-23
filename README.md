# Model genealogy starter

Predict which teachers contributed to a distilled model, including earlier
generations of teachers. This is a small template for the Constellation model
genealogy hackathon. Start by reading `example.py`, then the four modules in
`genealogy/`. Tests live separately in `tests/`.

## Run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --locked --python 3.11
uv run pytest -q
```

The tests build tiny random models locally and run on CPU, entirely offline.
They check correctness of the plumbing; they do not measure ancestry detection
performance. No challenge models or real labels have been released in this repo.

Once you have labeled development models and target models, replace the
placeholders in `examples/models.json` with Hugging Face IDs and commit SHAs:

```sh
uv run python example.py --k 1
uv run python -m genealogy.scoring predictions.json dev-answers.json
```

Use `--device cuda` to run on a GPU with a CUDA-enabled PyTorch installation.
The runner loads one model at a time. `examples/probes.txt` contains four toy
probes; replace or expand them for your method.

## Models and answers

```python
from genealogy import ModelAncestry
from genealogy.loading import attach_ancestry, load_model

model, tokenizer = load_model("org/dev-student", revision="COMMIT_SHA")
print(model.ancestry)  # ModelAncestry, or None when the label is unavailable

# Organizer example: attach known labels before saving a development model.
ancestry = ModelAncestry(
    "org/dev-student",
    teachers=(
        ModelAncestry("teacher-a", teachers=(ModelAncestry("root"),)),
        ModelAncestry("teacher-b"),
    ),
    teacher_weights=(0.7, 0.3),  # Optional, in the same order as teachers.
    data_type="code",         # Optional distillation-data description.
)
attach_ancestry(model, ancestry)
model.save_pretrained("labeled-dev-model")
tokenizer.save_pretrained("labeled-dev-model")
assert load_model("labeled-dev-model")[0].ancestry == ancestry
```

`ModelAncestry` is an inverted family tree: each node contains its direct
teachers. A root has `teachers=()`, meaning **known to have no distillation
teachers**. This differs from `model.ancestry is None`, meaning **unknown**.
Edges describe distillation, not the checkpoint used to initialize training.
Use stable, unique model IDs. Shared ancestors may appear in multiple branches;
their labels must agree. Cycles and duplicate direct teachers are rejected.

`teacher_weights`, when known, are fractions of this student's teacher-generated
training examples, summing to one. They are not causal estimates of performance
contribution. Omit them when unknown. `data_type` describes this node's
distillation data. Both fields are optional and unscored in this initial version.

Labels serialize as ordinary JSON in `config.json` under `model_ancestry`;
loading reconstructs the Python class. This uses standard Hugging Face
[`from_pretrained` / `save_pretrained`](https://huggingface.co/docs/transformers/v4.57.6/en/main_classes/configuration)
without custom model code. **Organizers must omit this field from held-out
model configs and keep their answers private**, including model cards and other
metadata. The participant baseline only reads reference-model labels.

## Scoring and submission

An answer or prediction file maps each target ID to a serialized ancestry:

```json
{
  "student": {
    "model_id": "student",
    "teachers": [{"model_id": "teacher", "teachers": []}]
  }
}
```

The initial primary metric is **macro edge F1**. For each target, turn its entire
ancestry into a set of directed `(student, teacher)` edges, then compute
`2 * |predicted ∩ answer| / (|predicted| + |answer|)`. Shared edges count once.
Two empty trees score 1; one empty and one nonempty tree score 0. Average over
targets, with equal weight per target. An additional `exact_match` metric reports
the fraction of targets whose entire edge sets match. Teacher order, weights,
and data descriptions do not affect either metric. For example, recovering one
of two teacher edges with no extra edges gives F1 of 2/3.

Submission IDs must match the answer IDs exactly. Missing/extra targets,
mismatched root IDs, and invalid ancestries raise errors. Private evaluation
uses this same `genealogy.scoring.score` function with private answer files;
freeze the scoring version before the event.

Submit `predictions.json`, your code, and a completed `WRITEUP.md`. Record model
commit SHAs, probes, commands, hardware, and runtime so others can reproduce it.

## Baselines

- `no_teachers(id)`: predict no distillation teachers.
- `majority(id, labels)`: copy the most frequent complete reference genealogy.
- `knn(id, features, reference_features, labels, k=1)`: vote among the `k`
  nearest reference models by Euclidean distance between loss-feature vectors.
  Copy the winning genealogy onto the target root. Votes are uniform; ties
  favor the nearest reference (manifest order breaks equal-distance ties).

`loss_features` computes one mean next-token negative log-likelihood per probe
sequence, truncated to 128 tokens. All models use the same ordered probes.
There is no feature scaling or learned classifier. Tokenization affects loss,
so start with models sharing a tokenizer; cross-tokenizer comparisons can be
confounded ([Hugging Face's explanation](https://huggingface.co/docs/transformers/v4.57.6/en/perplexity)).
These are starting points, with no claimed accuracy on distilled models.
