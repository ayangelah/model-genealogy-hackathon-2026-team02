# Model genealogy starter

Predict which teachers contributed to a student model across reasoning, math,
instruction following, and agentic tasks. This starter helps you prepare a
submission and includes a small model-probing baseline you can adapt.

## Prepare your first submission

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). These
commands use Python 3.11 without installing the model dependencies. Try them
first with the synthetic roster and example:

```sh
uv run --no-project --python 3.11 python example.py
uv run --no-project --python 3.11 python example.py --validate examples/submission.json
```

The first command writes `predictions.json` with an empty object for each
student. The [example submission](examples/submission.json) shows how to fill
in cells. Use your own method to produce forecasts for the event.

Set `SERVER` to the evaluation server URL from the organizers, then fetch the
challenge manifest and build a template for the current roster:

```sh
curl --fail-with-body "$SERVER/v1/challenge" -o challenge.json
uv run --no-project --python 3.11 python example.py --challenge challenge.json --output predictions.json
```

Include every student listed in the manifest, across both splits. The keys
`reasoning`, `math`, `IF`, and `agentic` each map candidate teacher IDs to
forecasts. Use only the teachers listed for that student. You can mix these
forecast formats within the same file:

- `0.8` means an 80% probability of a positive contribution.
- `{"mean": 12, "variance": 4}` estimates the amount in millions of tokens.
  Variance is optional and is measured in squared millions of tokens.

You can omit a capability or teacher. The server treats omitted cells as zero
forecasts. You can use an empty object for a student.

After filling in your file, validate it locally and submit using your team API
key in the `TEAM_API_KEY` environment variable:

```sh
uv run --no-project --python 3.11 python example.py --challenge challenge.json --validate predictions.json
curl --fail-with-body "$SERVER/v1/submissions" \
  -H "Authorization: Bearer $TEAM_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: submission-1" \
  --data-binary @predictions.json
```

Use a different idempotency key for each intended entry and reuse it when
retrying the same file. The server returns `429` with a `Retry-After` header
when the team's cooldown is active. The dashboard shows score history and
public-set visualizations. Use [WRITEUP.md](WRITEUP.md) to document your method.

## Probe models locally

Sync the locked environment for PyTorch and the pinned Transformers model
loader:

```sh
uv sync --locked --python 3.11
```

Put your labeled reference and target model IDs and commit SHAs in
`examples/models.json`. The baseline loads one model at a time and calculates
one next-token loss feature per probe.

```sh
uv run --locked python example.py --models examples/models.json \
  --probes examples/probes.txt --k 1 --output local-ancestries.json
```

Use `--device cuda` for a CUDA-enabled installation. Expand the toy probes in
`examples/probes.txt` for your experiments. The baseline compares token-loss
vectors by Euclidean distance. It works best as a starting point when models
share a tokenizer, since tokenization affects loss.

The local baseline emits ancestry trees for development diagnostics. The
evaluation API expects the per-capability prediction file above. If you have
labeled development ancestry trees, compare them offline:

```sh
uv run --locked python -m genealogy.scoring local-ancestries.json dev-answers.json
```

[`genealogy/loading.py`](genealogy/loading.py) attaches a `ModelAncestry` when
a development checkpoint supplies a `model_ancestry` config entry. A missing
label is represented by `None`. A labeled model with an empty `teachers`
tuple is a known root. The tree's edges describe distillation contributions.

## Development checks

Install the local Git hooks once per clone:

```sh
uv run --locked pre-commit install --hook-type pre-commit --hook-type pre-merge-commit
```

Both hooks run the locked `ty` checker over the project. GitHub Actions runs
the same type check, Ruff, and pytest on pushes and pull requests.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
uv run --locked pytest -q
```

Tests use synthetic predictions and tiny random models on CPU. They run
offline without challenge checkpoints or service credentials.
