# Model genealogy starter

Workspace for the Constellation Model Genealogy Hackathon. Use
[WRITEUP.md](WRITEUP.md) to record your method and results.

## Quick start

The checked-in roster contains three tiny demo checkpoints and works with the
demo evaluator. The challenge roster will replace it when checkpoints are ready.
`PUBLIC_MODELS` and `PRIVATE_MODELS` list student metadata, and `STUDENT_MODELS`
looks it up by ID. Each entry lists its allowed teacher IDs and pins a Hugging
Face checkpoint revision.

Run `uv sync --locked` to install the starter and nnterp, then use `uv run python`.

```python
from genealogy.models import DEMO_PUBLIC_A

model = DEMO_PUBLIC_A.load_model(device="cpu")
```

For gated checkpoints, sign in with `hf auth login` using an account that
has access. Set `GENEALOGY_SERVER_URL` to your evaluator's base URL and
`TEAM_API_KEY` to your team's key in your environment.

Run `uv run example.py` to ask SmolLM2-135M-Instruct which model it identifies
as, using its allowed teachers as choices. It assigns a reasoning prediction
of `1.0` to the selected teacher, submits a dry run, and prints the public scores.

```python
from genealogy import PRIVATE_MODELS, PUBLIC_MODELS, AmountPrediction, DistillationPrediction
from genealogy.models import DEMO_PUBLIC_A

prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
teacher_a, teacher_b, _ = DEMO_PUBLIC_A.possible_teachers
prediction.predictions[DEMO_PUBLIC_A.id]["reasoning"] = {
    teacher_a: 0.8,
    teacher_b: AmountPrediction(mean=12.0, variance=4.0),
}
preview = prediction.submit()
print(preview.public_score, preview.public_student_scores)

prediction.predictions.update({student.id: {} for student in PRIVATE_MODELS})
official = prediction.submit(dry_run=False)
print(official.public_score, official.private_score)
```

For a teacher-wide guess, set `prediction.predictions[student.id][teacher_id] = 1.0`
to fill all four capabilities for that teacher. You can use any probability from
0 to 1. A capability-specific forecast overrides the teacher-wide guess for
that capability. Token estimates go under a capability.

Use `reasoning`, `math`, `IF`, or `agentic` for capabilities. A cell can be a
probability from 0 to 1 or an `AmountPrediction` with a mean in millions of
tokens and an optional variance in squared millions of tokens. Omitted cells
default to zero. Dry runs require every public student and return
overall and per-student public scores without using a submission slot. Official entries
require every student, and an empty object is valid for any student. A cooldown
response raises `HTTPError` with status 429 and a `Retry-After` header. To retry
an official request safely after a connection error, pass the same
`idempotency_key` to both attempts.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set up
the locked Python environment and local Git hooks:

```sh
uv sync --locked --python 3.11
uv run --locked pre-commit install --hook-type pre-commit --hook-type pre-merge-commit
```

The hooks run `ty` for commits and merge commits. GitHub Actions runs Ruff,
`ty`, and the submission client test on pushes and pull requests.

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
uv run --locked python -m unittest discover -s tests
```
