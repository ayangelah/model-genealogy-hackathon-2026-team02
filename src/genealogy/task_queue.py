"""Direct SQLite task queue and GPU controller (standard library only)."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

if __package__:
    from .queue_executors import Executors, executor_spec
    from .queue_telemetry import TelemetryPublisher
    from .task_executor import execute as execute
    from .task_executor import run_process as run_process
else:
    # Direct script execution puts this directory on sys.path.
    from queue_executors import Executors, executor_spec  # ty: ignore[import-not-found]
    from queue_telemetry import TelemetryPublisher  # ty: ignore[import-not-found]
    from task_executor import execute as execute  # ty: ignore[import-not-found]
    from task_executor import run_process as run_process  # ty: ignore[import-not-found]

DEFAULT_DATABASE = Path(
    "/Users/clayjones/code/model-genealogy-hackathon-2026-team02/task_queue.sqlite3"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_priorities (
    experiment_root TEXT PRIMARY KEY,
    priority INTEGER NOT NULL,
    approval TEXT NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS host_telemetry (
    host TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    commit_sha TEXT NOT NULL,
    script TEXT NOT NULL,
    config TEXT NOT NULL,
    runner TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK(status IN ('queued', 'running', 'succeeded', 'failed')),
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    host TEXT,
    gpu TEXT,
    worker TEXT,
    output_dir TEXT,
    returncode INTEGER,
    error TEXT
);
CREATE INDEX IF NOT EXISTS queued_order
    ON tasks(created, id) WHERE status = 'queued';
CREATE INDEX IF NOT EXISTS task_status_created ON tasks(status, created, id);
CREATE INDEX IF NOT EXISTS task_status_finished
    ON tasks(status, finished DESC, id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS gpu_reservation
    ON tasks(host, gpu) WHERE status = 'running';
"""


def validate_estimate(config: dict) -> None:
    seconds = config.get("estimated_runtime_seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("estimated_runtime_seconds must be a positive finite number")
    lane = config.get("scheduling_lane")
    if lane is not None:
        if lane != "long":
            raise ValueError("Only an explicit long-lane override is supported")
        approval = config.get("scheduling_lane_approval")
        if not isinstance(approval, str) or not approval.strip():
            raise ValueError("A long-lane override requires explicit user approval")
    capacity = 2 if is_fast(config) else 6
    count = config.get("gpu_count", 1)
    if type(count) is not int or not 1 <= count <= capacity:
        raise ValueError(f"gpu_count must be between 1 and {capacity} for this lane")


def is_fast(config: dict) -> bool:
    # Explicit opt-in can restrict a short job to the long lane, never vice versa.
    if config.get("scheduling_lane") == "long":
        return False
    seconds = config.get("estimated_runtime_seconds")
    return type(seconds) in (int, float) and 0 < seconds < 3600


class Queue:
    def __init__(self, database: Path):
        self.database = database.resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            # WAL lets dashboard snapshots coexist with scheduler/telemetry writes.
            # Keep SQLite's default FULL synchronous durability.
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
            if not {"github_user", "executor"} <= columns:
                db.execute("BEGIN IMMEDIATE")
                # Another process may have migrated between the read and lock.
                columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
                if "github_user" not in columns:
                    db.execute("ALTER TABLE tasks ADD COLUMN github_user TEXT")
                if "executor" not in columns:
                    db.execute("ALTER TABLE tasks ADD COLUMN executor TEXT")

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def set_experiment_priority(
        self, experiment_root: str, priority: int, approval: str
    ):
        """Explicit operator ordering rule; covers present and future queued tasks."""
        if not experiment_root or type(priority) is not int or not approval.strip():
            raise ValueError("Experiment, integer priority, and approval are required")
        with self.connect() as db:
            db.execute(
                "INSERT INTO experiment_priorities VALUES (?, ?, ?, ?) "
                "ON CONFLICT(experiment_root) DO UPDATE SET "
                "priority=excluded.priority, approval=excluded.approval, "
                "updated=excluded.updated",
                (experiment_root, priority, approval, time.time()),
            )

    def enqueue(
        self,
        repo: Path,
        commit: str,
        script: str,
        config: dict[str, Any],
        runner: list[str],
        github_user: str | None = None,
    ) -> str:
        validate_estimate(config)
        gpu_count = config.get("gpu_count", 1)
        if type(gpu_count) is not int or not 1 <= gpu_count <= 8:
            raise ValueError("gpu_count must be an integer between 1 and 8")
        if github_user is not None and not re.fullmatch(
            r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", github_user
        ):
            raise ValueError("github_user must be a GitHub username without @")
        if not runner or not all(isinstance(arg, str) and arg for arg in runner):
            raise ValueError("runner must be a nonempty JSON array of strings")
        script_path = Path(script)
        if script_path.is_absolute() or ".." in script_path.parts:
            raise ValueError("script must be a repository-relative path")
        sha = git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}"
        )
        # Check the committed file, never the caller's working copy.
        entry = git(repo, "ls-tree", sha, "--", script_path.as_posix())
        if not entry or entry.split()[0] not in ("100644", "100755"):
            raise ValueError("script must be a regular file in the selected commit")
        task_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO tasks(id, commit_sha, script, config, runner, created, "
                "github_user) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    sha,
                    script,
                    json.dumps(config),
                    json.dumps(runner),
                    time.time(),
                    github_user,
                ),
            )
        return task_id

    def claim(
        self,
        host: str,
        gpu: str,
        worker: str,
        outputs: Path,
        executor: dict | None = None,
        available_gpus: list[str] | None = None,
        fast_gpus: list[str] | None = None,
    ) -> dict | None:
        with self.connect() as db:
            # Avoid taking the writer lock for every idle GPU every poll. This is
            # only a hint: selection and reservation are rechecked atomically below.
            if (
                db.execute(
                    "SELECT 1 FROM tasks WHERE status = 'queued' LIMIT 1"
                ).fetchone()
                is None
            ):
                return None
            db.execute("BEGIN IMMEDIATE")
            reserved = {
                device
                for row in db.execute(
                    "SELECT gpu FROM tasks WHERE host = ? AND status = 'running'",
                    (host,),
                )
                for device in row["gpu"].split(",")
            }
            if gpu in reserved:
                return None
            pending = db.execute(
                "SELECT * FROM tasks WHERE status = 'queued' "
                "ORDER BY COALESCE((SELECT priority FROM experiment_priorities "
                "WHERE experiment_root=json_extract(tasks.config, "
                "'$.experiment_root')), 0) DESC, created, id"
            ).fetchall()
            candidates = list(dict.fromkeys([gpu, *(available_gpus or [])]))
            task = None
            for candidate in pending:
                config = json.loads(candidate["config"])
                slow = fast_gpus is not None and not is_fast(config)
                if slow and gpu in fast_gpus:
                    continue
                free = [
                    device for device in candidates
                    if device not in reserved
                    and (not slow or device not in fast_gpus)
                ]
                count = config.get("gpu_count", 1)
                if len(free) < count:
                    return None
                task = candidate
                break
            if task is None:
                return None
            assigned = ",".join(free[:count])
            db.execute(
                "UPDATE tasks SET status = 'running', started = ?, host = ?, gpu = ?, "
                "worker = ?, output_dir = ?, executor = ? WHERE id = ?",
                (
                    time.time(),
                    host,
                    assigned,
                    worker,
                    str(outputs.resolve() / task["id"]),
                    json.dumps(executor) if executor else None,
                    task["id"],
                ),
            )
            return dict(
                db.execute("SELECT * FROM tasks WHERE id = ?", (task["id"],)).fetchone()
            )

    def finish(self, task_id: str, worker: str, returncode: int, error: str | None):
        with self.connect() as db:
            result = db.execute(
                "UPDATE tasks SET status = ?, finished = ?, returncode = ?, error = ? "
                "WHERE id = ? AND worker = ? AND status = 'running'",
                (
                    "succeeded" if returncode == 0 else "failed",
                    time.time(),
                    returncode,
                    error,
                    task_id,
                    worker,
                ),
            )
            if result.rowcount != 1:
                raise RuntimeError(f"task {task_id} is no longer owned by this worker")

    def recover(self, task_id: str):
        """Release an abandoned reservation; do not silently rerun a task."""
        with self.connect() as db:
            result = db.execute(
                "UPDATE tasks SET status = 'failed', finished = ?, returncode = -1, "
                "error = 'Manually recovered after stopping worker and task' "
                "WHERE id = ? AND status = 'running'",
                (time.time(), task_id),
            )
            if result.rowcount != 1:
                raise ValueError("no running task with that ID")

    def running(self, host: str) -> list[dict]:
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM tasks WHERE status = 'running' AND host = ?", (host,)
                )
            ]

    def tasks(self) -> list[dict]:
        with self.connect() as db:
            return [
                dict(row) for row in db.execute("SELECT * FROM tasks ORDER BY created")
            ]


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


@contextmanager
def controller_lock(database: Path) -> Generator[None]:
    """One controller per database; kernel releases the lock on process exit."""
    lock_path = str(database) + ".controller.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"a controller is already running for {database}"
            ) from exc
        yield
    finally:
        os.close(descriptor)


def controller(
    queue: Queue,
    repo: Path,
    gpus: list[str],
    outputs: Path,
    workspaces: Path,
    poll: float,
    once: bool = False,
    executor: str = "process",
    fast_gpus: list[str] | None = None,
):
    """Schedule and reconcile durable executors; shutdown leaves tasks running."""
    if not gpus or len(set(gpus)) != len(gpus) or poll <= 0:
        raise ValueError("provide distinct GPUs and a positive poll interval")
    if executor not in ("process", "systemd"):
        raise ValueError("unknown executor backend")
    if fast_gpus is not None and (
        len(fast_gpus) != 2
        or len(set(fast_gpus)) != 2
        or not set(fast_gpus) < set(gpus)
    ):
        raise ValueError("fast_gpus must contain two distinct GPUs from --gpus")
    stop = threading.Event()
    controller_id = uuid.uuid4().hex
    attempted: set[str] = set()
    skipped: dict[str, str] = {}
    telemetry_deadline = time.monotonic() + 30
    executors = Executors()
    host = socket.gethostname()
    spec = executor_spec(queue.database, repo, workspaces, executor)

    def shutdown(_signum, _frame):
        stop.set()

    with (
        controller_lock(queue.database),
        TelemetryPublisher(queue.database) as telemetry,
    ):
        previous = {
            sig: signal.signal(sig, shutdown) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            print(
                f"Controller {controller_id} watching {queue.database}; "
                f"GPUs: {', '.join(gpus)}; executor: {executor}",
                flush=True,
            )
            while not stop.is_set():
                executors.reap()
                running = queue.running(host)
                for task in running:
                    if stop.is_set():
                        break
                    try:
                        result = executors.poll(task)
                        if result is not None:
                            code, error = result
                            queue.finish(task["id"], task["worker"], code, error)
                            status = "succeeded" if code == 0 else "failed"
                            print(
                                f"{task['id']} -> {status} (exit {code})",
                                flush=True,
                            )
                    except Exception as exc:
                        executors.notice(task, f"reconciliation blocked: {exc}")
                reserved = {
                    device
                    for task in queue.running(host)
                    for device in task["gpu"].split(",")
                }
                for gpu in gpus:
                    if stop.is_set():
                        break
                    if gpu in reserved or (once and gpu in attempted):
                        continue
                    reason = telemetry.gpu_unavailable_reason(gpu)
                    if reason:
                        if skipped.get(gpu) != reason:
                            print(f"GPU {gpu}: skipping — {reason}", flush=True)
                            skipped[gpu] = reason
                        continue
                    skipped.pop(gpu, None)
                    attempted.add(gpu)
                    available = [
                        device
                        for device in gpus
                        if device not in reserved
                        and not (once and device in attempted and device != gpu)
                        and telemetry.gpu_unavailable_reason(device) is None
                    ]
                    task = queue.claim(
                        host,
                        gpu,
                        controller_id,
                        outputs,
                        spec,
                        available_gpus=available,
                        fast_gpus=fast_gpus,
                    )
                    if task is not None:
                        reserved.update(task["gpu"].split(","))
                        attempted.update(task["gpu"].split(","))
                        print(f"{task['id']} -> GPU {task['gpu']}", flush=True)
                        # The next pass launches from the durable claim. If the
                        # controller exits now, its replacement resumes that step.
                if once and not queue.running(host):
                    all_busy = len(skipped) == len(gpus) and all(
                        reason.startswith("GPU in use") for reason in skipped.values()
                    )
                    if attempted or all_busy or time.monotonic() >= telemetry_deadline:
                        break
                stop.wait(poll)
        finally:
            executors.reap()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            print(
                "Controller stopped; task executors and GPU reservations preserved",
                flush=True,
            )


# Compatibility for existing callers; scheduling now belongs to one controller loop.
worker = controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE)
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("enqueue")
    submit.add_argument("--repo", type=Path, default=Path.cwd())
    submit.add_argument("--commit", required=True)
    submit.add_argument("--script", required=True)
    submit.add_argument(
        "--github-user",
        default=os.environ.get("GITHUB_USER"),
        help="Submitter GitHub username (or set GITHUB_USER)",
    )
    submit.add_argument("--config", type=Path, required=True, nargs="+")
    submit.add_argument(
        "--runner",
        default=json.dumps([sys.executable]),
        help='JSON argv prefix, e.g. ["uv", "run", "--locked", "python"]',
    )
    run = commands.add_parser(
        "controller", aliases=["worker"], help="Continuously assign and supervise tasks"
    )
    run.add_argument("--repo", type=Path, default=Path.cwd())
    run.add_argument(
        "--gpus", required=True, help="Comma-separated GPU UUIDs or indices"
    )
    run.add_argument(
        "--fast-gpus", help="Two reserved GPUs for estimates under 3600 seconds"
    )
    run.add_argument("--outputs", type=Path, default=Path("outputs"))
    run.add_argument(
        "--workspaces",
        type=Path,
        default=Path(tempfile.gettempdir()) / "genealogy-tasks",
    )
    run.add_argument(
        "--executor",
        choices=("process", "systemd"),
        default="process",
        help="Use systemd for independent production task services",
    )
    run.add_argument("--poll", type=float, default=2)
    run.add_argument("--once", action="store_true", help="Run at most one task per GPU")
    commands.add_parser("list")
    recover = commands.add_parser(
        "recover", help="Mark an abandoned running task failed"
    )
    recover.add_argument("task_id")
    recover.add_argument(
        "--confirm-stopped",
        action="store_true",
        required=True,
        help="Confirm worker AND child processes have been stopped",
    )
    args = parser.parse_args()
    queue = Queue(args.db)
    if args.command == "enqueue":
        if not args.github_user:
            parser.error("enqueue requires --github-user or GITHUB_USER")
        runner = json.loads(args.runner)
        if not isinstance(runner, list):
            parser.error("--runner must be a JSON array")
        configs = [json.loads(path.read_text()) for path in args.config]
        if not all(isinstance(config, dict) for config in configs):
            parser.error("configs must be JSON objects")
        for config in configs:
            validate_estimate(config)
        # Resolve once so a moving branch cannot split a submitted batch.
        sha = git(
            args.repo,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{args.commit}^{{commit}}",
        )
        for config in configs:
            print(
                queue.enqueue(
                    args.repo, sha, args.script, config, runner, args.github_user
                )
            )
    elif args.command in ("controller", "worker"):
        gpus = [gpu.strip() for gpu in args.gpus.split(",")]
        if not all(gpus) or len(set(gpus)) != len(gpus) or args.poll <= 0:
            parser.error("provide distinct GPUs and a positive poll interval")
        controller(
            queue,
            args.repo.resolve(),
            gpus,
            args.outputs.resolve(),
            args.workspaces.resolve(),
            args.poll,
            args.once,
            args.executor,
            args.fast_gpus.split(",") if args.fast_gpus else None,
        )
    elif args.command == "list":
        print(json.dumps(queue.tasks(), indent=2))
    else:
        queue.recover(args.task_id)


if __name__ == "__main__":
    main()
