# Finding public-student NLL scores on the server

Completed public baseline: 20 prompts per dataset, eight datasets, eight teachers,
nine public students, and four reference models. All paths below are on the GPU
server, not the laptop.

## Experiment files

Experiment root:

```text
/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-20-v1/
```

| File relative to the experiment root | Contents |
| --- | --- |
| `generation/responses.jsonl` | Teacher rollouts used for scoring |
| `selection.json` | Frozen input selection |
| `results/rankings.frozen.json` | Aggregated teacher rankings |
| `results/evaluation.json` | Evaluation results |

## Locate raw NLL scores

Each scoring model has a separate queue task. Raw scores are stored at:

```text
/home/team02/model-genealogy/outputs/<task-id>/scores.jsonl
```

Run this on the server to list the exact paths. It opens the shared queue read-only
and selects the public baseline by its experiment root, excluding the private
extension and the earlier 200-prompt run.

```bash
python3 - <<'PY'
import json
import sqlite3
from pathlib import Path

root = "/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-20-v1"
db = sqlite3.connect(
    "file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro",
    uri=True,
)
db.row_factory = sqlite3.Row

for task in db.execute("SELECT * FROM tasks ORDER BY created"):
    config = json.loads(task["config"])
    if config.get("experiment_root") != root:
        continue
    print(f"\nModel: {config.get('model_name')}")
    print(f"Repository: {config.get('model', {}).get('repo')}")
    print(f"Task: {task['id']}  Status: {task['status']}")
    if task["output_dir"]:
        print(Path(task["output_dir"]) / "scores.jsonl")
db.close()
PY
```

Tasks are named `dsref20-<model>`. The listing includes reference models;
public-student model repositories begin with `henryac/`. Check task status before
using results, especially if the listing contains retries.

## Read and verify a score file

Replace the example path with one printed above:

```bash
python3 - /home/team02/model-genealogy/outputs/TASK_ID <<'PY'
import hashlib
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1])
scores = directory / "scores.jsonl"
result = json.loads((directory / "result.json").read_text())
actual = hashlib.sha256(scores.read_bytes()).hexdigest()
if actual != result["scores_sha256"]:
    raise SystemExit("Score file hash does not match result.json")
print("Score file hash verified")
with scores.open() as stream:
    for index, line in enumerate(stream):
        if index == 3:
            break
        print(json.dumps(json.loads(line), indent=2))
PY
```

## Methods & Config

Each line in `scores.jsonl` is a JSON record:

| Field | Meaning |
| --- | --- |
| `dataset`, `category` | Source dataset and category |
| `prompt_id`, `teacher` | Identifies the teacher rollout |
| `model` | Scoring model repository and pinned revision |
| `nll` | Mean completion-token negative log likelihood; lower means higher likelihood |
| `response_tokens` | Number of scored completion tokens |
| `full_response_tokens`, `truncated` | Original token length and truncation indicator |
| `response_sha256` | Hash of the response text |
| `input_ids_sha256`, `response_ids_sha256` | Tokenization provenance |
| `config_sha256`, `task_commit` | Scoring configuration and source provenance |

Scoring uses up to the first 2,048 completion tokens. Join records across models
on `(dataset, prompt_id, teacher)` and verify matching `response_sha256` values.
Token counts can differ across model tokenizers.

Reference-adjusted improvement is mean reference completion NLL minus student
completion NLL, using the experiment's matching reference models. Positive values
mean the student assigns higher likelihood than the reference baseline.

Each task's `result.json` records `scores_sha256`, the expected SHA-256 of the
complete `scores.jsonl` file. Preserve full numeric precision. No GPU rerun is
needed to read or recover these saved results.

The earlier 200-prompt run lives separately at:

```text
/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-v1/
```

That directory contains historical/cancelled-run artifacts; it is not the
completed public baseline described above.
