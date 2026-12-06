# Repo instructions

- A GPU is considered empty and ready for scheduling when both memory usage and
  compute utilization are strictly below 10%, using fresh telemetry. This is
  preauthorized even when there is some memory or process activity. At or above
  either threshold, ask explicitly before using it. Queue reservations still apply.
- By default, keep each separate implementation or experiment in its own
  `src/experiments/<experiment_name>/` directory. Keep experiment-specific code,
  configuration, and documentation together there; put reusable shared code in
  `src/genealogy/`. Use `src/experiments/example/` as the initial example.

## GPU runtime estimates and lanes

- Every new task config must include a positive `estimated_runtime_seconds`, estimated
  by the submitting agent for total GPU reservation time including startup, model
  loading, execution, and artifact writes. Use measured similar runs when available.
- Estimates strictly below 3600 seconds may use any GPU (maximum 2 GPUs).
  GPUs 0–1 are reserved exclusively for these short tasks. Estimates of 3600 seconds
  or more may use only GPUs 2–7 (maximum 6 GPUs). Short tasks may borrow long-task
  GPUs; long tasks may never borrow reserved short-task GPUs.
- Existing queued tasks without estimates use the long-task lane. Running tasks
  finish undisturbed. Estimates are scheduling hints, not automatic kill deadlines.

## GPU execution: task queue only

- Route every GPU job through the shared SQLite task queue, including training,
  inference, evaluation, benchmarks, and GPU smoke tests. Do not launch GPU scripts
  directly with Python, shell commands, SSH, tmux, nohup, or a separate scheduler.
  CPU-only development/tests and read-only monitoring may run directly.
- Use the GPU host checkout `/home/team02/model-genealogy` and the persistent queue
  `/home/team02/model-genealogy/task_queue.sqlite3`. Pass that database explicitly
  with `--db`; do not create a separate queue or use the laptop database for GPU jobs.
- The central `genealogy-controller.service` must stay running. Check with
  `systemctl --user is-active genealogy-controller.service`; if it is inactive,
  start it with `systemctl --user start genealogy-controller.service`. Do not start
  a second controller. With `--executor systemd`, controller restarts preserve
  running tasks and reservations. Before the initial upgrade from the legacy
  controller (or when legacy tasks with `executor IS NULL` remain), wait for all
  running tasks to finish before restarting. Never stop per-task executor services
  merely to update the controller.
- Commit the task script and make that commit available in the server checkout
  before enqueueing. Submit the pinned commit, script path, JSON config, and your
  GitHub username using `--commit`, `--script`, `--config`, and `--github-user`.
  See the README's GPU task queue section for the full enqueue command.
- Let the controller assign GPUs and set `CUDA_VISIBLE_DEVICES`. Do not override
  its assignment. Queue behind existing jobs; never bypass reservations or use a
  GPU occupied by unrelated processes without explicit user approval, except
  under the preauthorized below-10% policy above.
- Write task artifacts to `TASK_OUTPUT_DIR` (`outputs/<task_id>`). The controller
  saves stdout, stderr, config, run metadata, and failure state there/in SQLite;
  files left in the per-task temporary checkout are removed during cleanup.
- Monitor with `python3 scripts/watch_task_queue.py` or the queue's `list` command.
  Report submitted task IDs. Never clear a stale reservation until the old
  controller/task processes are confirmed stopped; use the documented recovery
  command rather than editing SQLite state manually.

## Model weights cache (shared team02 account)

- Student weights are pre-provisioned at `/var/cache/genealogy-hackathon/hub`.
  Check the exact pinned snapshot there **before assuming a student is missing**.
  `/home/team02/student-model-cache` is a discoverability symlink to that directory.
  Load existing snapshots directly by absolute path, read-only; do not copy weights
  into the other cache. `genealogy.model_cache.find_cached_snapshot` checks this
  system cache first, then the shared HF cache, and verifies indexed shard presence.
  Weights-only snapshots also need inspection for `weights-*.safetensors`; their
  loader validates tensor coverage. Never infer a missing model solely from HF_HOME.
- Use the shared Hugging Face cache for new downloads and reference models. Before any download or
  model load, set:
    export HF_HOME=/home/team02/hf-cache
- Do not set HF_HOME, HF_HUB_CACHE or TRANSFORMERS_CACHE to any other path, and do
  not pass cache_dir or local_dir to download or load calls. local_dir makes a
  second full copy.
- Before downloading a model, check whether it is already in the shared cache and
  reuse it. If another process is already downloading the same model, wait for it
  instead of starting a second download.
- Download students at the pinned revision listed in src/genealogy/models.py.
- Never delete, move or modify anything inside the shared cache. Never copy weights
  out of it, and never call save_pretrained on a full model.
- Run `df -h /home/team02` before any download over 5 GB. If less than 500 GB would
  remain afterwards, stop and ask your user.
- Small outputs such as text generations, features and results go in your own
  workstream folder, not in the cache.

Before working in this repository, read `AGENTS.local.md` in the repository root
if it exists. It contains private, repo-scoped instructions that supplement this
shared file. Do not commit that file or copy its contents into tracked files.

Never print, log, or commit `.env` secrets.

## Shared server account

Everyone uses the same `team02` account. Keep work in your own workstream folder.
Never delete, move, or overwrite other people's files, and never switch branches
in a shared working folder.

## Keys and submissions

Never print, log, or commit API keys or tokens. Dry runs are free. Never make an
official submission without human authorization; it locks the team out for 30 minutes.

## Git

Add files by name, not with `git add -A` or `git add .`. Never commit model weights,
caches, or large data files.
