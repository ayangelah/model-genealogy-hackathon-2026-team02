# Model genealogy starter

Canonical repository: `https://github.com/ayangelah/genealogy-team1`.
Local and GPU-host checkouts must use this repository as `origin` and track `main`.
The GPU-host checkout is `/home/team02/model-genealogy`.

**Watch the server task queue and all eight GPUs:** run
`python3 scripts/watch_task_queue.py` from your local repository root.
Press Ctrl-C to exit. See [GPU task queue](#gpu-task-queue) for options.

Workspace for the Constellation Model Genealogy Hackathon. Use
[WRITEUP.md](WRITEUP.md) to record your method and results.

## Quick start

`PUBLIC_MODELS` and `PRIVATE_MODELS` list student metadata, and `STUDENT_MODELS`
looks it up by ID. Each entry lists its allowed teacher IDs and pins a Hugging
Face checkpoint revision. Check the [live challenge manifest](https://llmgenealogy.com/v1/challenge)
for the official roster, allowed teachers, and submission deadline.

| Teacher ID | Model |
| --- | --- |
| `large` | Mistral Large 4 |
| `beam` | Beam |
| `inkling` | Inkling 2 Small |
| `muse` | Muse Spark Open |
| `ergo` | Ergo |
| `maverick` | Llama 4 Maverick |
| `large3` | Mistral Large 3 |
| `nemotron` | NVIDIA Nemotron 3 Ultra |

Public `answer_key.json` files are available on each public checkpoint's
Hugging Face `main` branch.

On your assigned node, install the locked environment and list the checkpoints.

```sh
uv sync --locked --python 3.11
uv run --locked chat.py --list
```

Use `uv run --locked chat.py <student-id>` to chat with an inference-ready
checkpoint. Entries marked `weights only` are available for direct weight
analysis and require your own loader for inference.

Set `TEAM_API_KEY` to your team's key in your environment and run the example.
It loads one pinned public checkpoint, asks it which model it identifies as,
and submits a dry run with a reasoning guess for its chosen teacher.

```sh
export GENEALOGY_SERVER_URL=https://llmgenealogy.com
uv run --locked src/experiments/example/main.py
```

```python
from genealogy import PRIVATE_MODELS, PUBLIC_MODELS, AmountPrediction, DistillationPrediction

prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
student = PUBLIC_MODELS[0]
teacher_a, teacher_b = student.possible_teachers[:2]
prediction.predictions[student.id]["reasoning"] = {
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
default to zero. Dry runs accept any subset of public students, including a
single student, and return scores for that subset without using a submission slot. Official entries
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

## GPU task queue

Watch the server queue and all eight GPUs from your laptop (Python standard library only):

```sh
python3 scripts/watch_task_queue.py
# One snapshot:
python3 scripts/watch_task_queue.py --once
```

The script uses the SSH connection in the local `.env`; no `rr` command is needed.
It reads the server database without modifying it or restarting the controller.
Use `--interval 5` to change the refresh interval, or `--db PATH` for another server
queue. On the server itself, use `--local --db /home/team02/model-genealogy/task_queue.sqlite3`.
The compact host line shows CPU usage and system RAM usage (percent and used/total
GiB). GPU rows show compute utilization (GPU%), GPU memory utilization (VRAM%),
assigned task, GitHub username, and runtime. Queue counts and recent failures are
also shown.
CPU, RAM, GPU, and VRAM readings are green below 10%, yellow from 10% to below
90%, and red at 90% or above. GPU and VRAM use matching percentage formatting.
Headings are cyan, running tasks green, failures red, and idle GPU row labels gray.
Unassigned GPUs with activity are amber. Use `--no-color` or `NO_COLOR=1` to disable
colors. The live display fits the terminal without wrapping or scrolling.
The controller samples GPUs and host CPU in the background and caches readings in
SQLite every two seconds. Watchers read these cached values, including `--once`;
they never launch NVIDIA tools. System RAM is read directly from the watched host's
`/proc/meminfo`, using total minus available memory so reclaimable cache does not
count as used. Missing or stale controller telemetry is labeled explicitly.
The installed service uses `--executor systemd`: controller code updates and service
restarts preserve running tasks. The initial upgrade from a legacy controller
requires an idle window; see restart-safe updates below.
GPU memory or activity without an assigned queue task can belong to other processes.
Before assigning a task, the controller requires an idle GPU reading no older than
five seconds: memory usage and compute utilization must each be strictly below 10%.
GPUs at or above either threshold are skipped;
missing, stale, or unknown telemetry also keeps work queued. It automatically
reconsiders these GPUs on subsequent scheduling passes. This is a best-effort
check against unrelated processes, not an OS-level exclusive GPU lock.

New CLI submissions require `--github-user YOUR_GITHUB_USERNAME` (or `GITHUB_USER`).
This is a self-reported submitter label, not authentication. The updated enqueue
command adds the username column to existing databases automatically; old tasks
show `unknown`. An already-running controller can continue using the added column.

Every new task config must include a positive `estimated_runtime_seconds` for total
reservation time, including startup, loading, execution, and artifact writes.
The production controller reserves GPUs **0–1** for estimates **<3600 seconds**
(maximum two GPUs per task). Short tasks may also use GPUs **2–7**, including
mixed GPU groups. Tasks estimated at **≥3600 seconds** may use only GPUs **2–7**
(maximum six). Priority/FIFO ordering applies among eligible tasks. Existing queued tasks without estimates use the long-task lane; running tasks
finish undisturbed. Estimates do not impose a kill timeout. Generic controllers
can enable this split with `--fast-gpus 0,1` alongside their full `--gpus` list.

An explicitly user-approved task may set `scheduling_lane: "long"` with a nonempty
`scheduling_lane_approval` recording that approval. This keeps its honest runtime
estimate while restricting it to GPUs 2–7 and allowing up to six GPUs. It never
permits access to reserved GPUs 0–1. Do not set this override without user approval.

Runnable example configs live in `src/experiments/queue_example/`. After pulling
this commit on the GPU host, submit both with:

```sh
uv run python -m genealogy.task_queue --db /home/team02/model-genealogy/task_queue.sqlite3 enqueue \
  --github-user YOUR_GITHUB_USERNAME --commit HEAD \
  --script src/experiments/queue_example/main.py \
  --config src/experiments/queue_example/a.json src/experiments/queue_example/b.json \
  --runner '["python3"]'
```

These examples write `result.json` to the task output directory; they do not load a model.


**The controller should always be running on the GPU host. If it is not running,
start it before submitting work.** The installed service restarts automatically;
user lingering keeps it running after logout and starts it at boot.

```sh
# Run on the team02 GPU host.
systemctl --user is-active genealogy-controller.service
# If inactive:
systemctl --user start genealogy-controller.service
# Inspect status/logs:
systemctl --user status genealogy-controller.service --no-pager
journalctl --user -u genealogy-controller.service -n 50 --no-pager
```

Initial installation (after verifying the configured GPUs are empty):

```sh
mkdir -p ~/.config/systemd/user
cp src/genealogy/genealogy-controller.service ~/.config/systemd/user/
systemctl --user daemon-reload
loginctl enable-linger "$USER"
systemctl --user enable --now genealogy-controller.service
```

The service uses GPUs `0,1,2,3,4,5,6,7`, the repository at
`/home/team02/model-genealogy`, and the persistent, Git-ignored database
`/home/team02/model-genealogy/task_queue.sqlite3`. Enqueue and inspect server jobs
with that same explicit database path (the code's default path is on the laptop):

```sh
uv run python -m genealogy.task_queue --db /home/team02/model-genealogy/task_queue.sqlite3 list
uv run python -m genealogy.task_queue --db /home/team02/model-genealogy/task_queue.sqlite3 enqueue \
  --github-user YOUR_GITHUB_USERNAME \
  --commit HEAD --script src/experiments/your_experiment/main.py --config config.json
```

Do not launch a second foreground controller alongside the service. The database
must stay on the GPU host's local disk; the laptop database is a separate queue.

The queue uses SQLite directly; there is no separate server. Run these commands
on the GPU host, with the database on local disk (not NFS). Tasks use one GPU by default. Set `"gpu_count": 2` in the task JSON to
request two GPUs atomically (up to the lane capacity). The controller waits for
enough fresh idle GPUs, reserves them together, and sets `CUDA_VISIBLE_DEVICES`
to the complete assignment. Workers must not override it. Restart the central
controller with the updated code before submitting multi-GPU tasks; older
controllers do not understand this configuration. Start one long-running `controller` for the database: its central scheduling
loop assigns queued tasks to free GPU slots, launches independent executors,
collects results, and releases slots after process and checkout cleanup. It keeps
running when the queue is empty and picks up tasks and completed results on each
poll (default 2 seconds).
A process lock rejects a second controller for the same database. `worker` remains
an alias for compatibility. GPU UUIDs avoid index aliases. Reservations coordinate
this queue's tasks, not unrelated GPU processes; use only otherwise-empty GPUs.

```sh
# One task per JSON config; the script must exist in the specified commit.
uv run python -m genealogy.task_queue enqueue --github-user YOUR_GITHUB_USERNAME --commit HEAD \
  --script experiments/train.py --config configs/a.json configs/b.json \
  --runner '["uv", "run", "--locked", "python"]'

uv run python -m genealogy.task_queue controller --gpus 0,1 --repo .
uv run python -m genealogy.task_queue list
```

All commands accept `--db /absolute/path/queue.sqlite3` **before** the subcommand.
`enqueue` resolves the commit to a full SHA and stores each config in SQLite.
The controller needs a local repository containing that commit; fetch it beforehand if
necessary. Uncommitted edits are never included. Each execution clones the local
repository into a fresh task-ID-prefixed temporary directory and explicitly
checks out the pinned commit. The temporary checkout is removed after execution.
Submodules and Git LFS downloads are not initialized automatically.

The command is `<runner> <checked-out-script> --config <absolute-config.json>`.
The default runner is the enqueue command's Python executable; use the explicit
`uv run --locked python` runner above to install dependencies from the pinned
checkout's lockfile. Tasks are trusted code and inherit the controller's environment
(excluding service-manager identity/listener variables and its GPU assignment).
The script runs with the checkout as its working directory, its selected GPU in
`CUDA_VISIBLE_DEVICES` (CUDA device `0` inside the task), and these variables:

| Variable | Value |
| --- | --- |
| `TASK_ID` | Unique task ID |
| `TASK_COMMIT` | Full pinned commit SHA |
| `TASK_CONFIG` | Absolute JSON config path |
| `TASK_OUTPUT_DIR` | Absolute persistent artifact directory |

`outputs/<task_id>/` retains `stdout.log`, `stderr.log`, `config.json`, and
`run.json` (command, commit, GPU, timing, and exit/error details). Write model
artifacts to `TASK_OUTPUT_DIR`; files left in the temporary checkout are removed.
`--outputs` and `--workspaces` override controller storage locations. `--once` runs
at most one task per available GPU, waiting up to 30 seconds for initial telemetry.
Tasks that cannot be assigned remain queued. A nonzero script exit marks the task
failed and the controller continues to the next task. Failed artifact writes are
reported through executor state stored separately beside the database. If that
state storage also fails, retain the reservation for manual recovery.

### Restart-safe controller and queue updates

The installed controller uses `--executor systemd`. Every task runs in an independent
`genealogy-task-<task_id>.service`, outside the controller's cgroup. SIGINT, SIGTERM,
and controller crashes leave those task services running. The replacement controller
adopts existing reservations and collects their results; it never retries a started task.
A reserved GPU stays reserved even if its utilization falls below 10%.

Each claim stores a versioned executor descriptor in SQLite. Its manifest, frozen
standard-library executor script, launch marker, lock, and atomic completion record
live under `<database>.executors/<task_id>/`. Do not remove these files while tasks
are running or awaiting reconciliation. Executors never open SQLite and never import
code from the mutable controller checkout. Task scripts still run at their pinned
Git commits. Completed results can wait safely for the controller/database to return.

For subsequent updates, fetch and fast-forward the server checkout without switching
branches, then reload the service definition if it changed and restart the controller:

```sh
# First installation of this architecture: wait for legacy running tasks to finish.
cp src/genealogy/genealogy-controller.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart genealogy-controller.service
```

The first upgrade from the legacy threaded controller still requires **zero running
tasks**: its shutdown handler terminates its children. After that upgrade, queued and
running tasks can continue across controller updates. Never roll back to the legacy
controller while new executors are active. New migrations must remain additive and
backward compatible with queue clients and executor protocol v1; do not replace the
live database, drop required fields, or change status semantics during active runs.
Short SQLite write locks delay scheduling/reconciliation, not task computation.

The portable default `--executor process` is intended for CPU tests or foreground
controllers outside systemd. It survives controller signals via detached processes,
but cannot protect tasks from a service manager killing the controller's entire
cgroup. Use `--executor systemd` on the GPU host. Both backends retain reservations
when an executor disappears without a valid result; unknown protocol versions also
fail closed. A host reboot does not resume interrupted task computation.

To inspect or explicitly stop one task (this is cancellation, not a controller update):

```sh
systemctl --user status genealogy-task-TASK_ID.service --no-pager
systemctl --user stop genealogy-task-TASK_ID.service
```

A normal executor stop records failure after cleanup. If it was killed before recording
a result, verify its service **and all task processes** have stopped, then release the
stale reservation using the explicit server database:

```sh
uv run python -m genealogy.task_queue --db /home/team02/model-genealogy/task_queue.sqlite3 recover TASK_ID --confirm-stopped
```

Recovery marks the old task failed. Enqueue a new task to retry; existing artifacts and
executor records are retained. There are no automatic retries or lease expiration.

CPU-only restart regression tests use synthetic telemetry and temporary databases:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_queue_restart.py'
# On a Linux host with user systemd, also verify independent service cgroups:
GENEALOGY_TEST_SYSTEMD=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_queue_restart.py'
```

### SQLite performance checks

The controller initializes WAL mode with SQLite's default FULL synchronous
commits. Dashboard snapshots can coexist with writers; task claims still reserve
the GPU and task in one `BEGIN IMMEDIATE` transaction. Empty-queue polls do not
take a writer lock. Database, WAL, and shared-memory files remain on local storage
and are Git-ignored; use SQLite's backup API for a live backup, not a raw copy of
only the `.sqlite3` file.

The dashboard reads exact counts from a covering index and loads only this host's
running tasks, the next three queued tasks, and the latest three failures. Counts
still scale with history size; the one-shot `list` command intentionally returns
full history. Reproduce the synthetic read/write benchmark and query plans without
touching the live queue:

```sh
python3 scripts/benchmark_queue_sqlite.py --rows 1000 100000 --repeats 5 \
  --output outputs/sqlite-perf/results.json
```

Experiment queue priority can be set through
`Queue.set_experiment_priority(experiment_root, priority, approval)` after an
explicit user request. Higher values run first; unmatched experiments default to
zero, and equal priorities retain FIFO ordering. The persistent rule covers both
existing and future queued tasks with that exact `config.experiment_root`.
Running reservations, telemetry eligibility, and atomic multi-GPU claims are
unchanged. Set the rule to zero to restore ordinary FIFO ordering.
