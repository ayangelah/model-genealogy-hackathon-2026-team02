"""Direct SQLite task queue and GPU worker (standard library only)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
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
CREATE UNIQUE INDEX IF NOT EXISTS gpu_reservation
    ON tasks(host, gpu) WHERE status = 'running';
"""


class Queue:
    def __init__(self, database: Path):
        self.database = database.resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection]:
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def enqueue(
        self,
        repo: Path,
        commit: str,
        script: str,
        config: dict[str, Any],
        runner: list[str],
    ) -> str:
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
                "INSERT INTO tasks(id, commit_sha, script, config, runner, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    sha,
                    script,
                    json.dumps(config),
                    json.dumps(runner),
                    time.time(),
                ),
            )
        return task_id

    def claim(self, host: str, gpu: str, worker: str, outputs: Path) -> dict | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            busy = db.execute(
                "SELECT 1 FROM tasks WHERE host = ? AND gpu = ? AND status = 'running'",
                (host, gpu),
            ).fetchone()
            if busy:
                return None
            task = db.execute(
                "SELECT * FROM tasks WHERE status = 'queued' "
                "ORDER BY created, id LIMIT 1"
            ).fetchone()
            if task is None:
                return None
            db.execute(
                "UPDATE tasks SET status = 'running', started = ?, host = ?, gpu = ?, "
                "worker = ?, output_dir = ? WHERE id = ?",
                (
                    time.time(),
                    host,
                    gpu,
                    worker,
                    str(outputs.resolve() / task["id"]),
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


def run_process(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    stdout,
    stderr,
    stop: threading.Event,
) -> int:
    """Stop the entire process group before releasing its GPU reservation."""
    if stop.is_set():
        raise InterruptedError("worker is stopping")
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        while True:
            if stop.is_set():
                raise InterruptedError("worker interrupted")
            try:
                return process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
    finally:
        # Also remove background children of a script that has already exited.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def execute(task: dict, repo: Path, workspaces: Path, stop: threading.Event) -> tuple:
    output = Path(task["output_dir"])
    code = -1
    error = None
    metadata = dict(task)
    created_output = False
    try:
        output.mkdir(parents=True, exist_ok=False)
        created_output = True
        config_path = output / "config.json"
        config_path.write_text(task["config"] + "\n")
        workspaces.mkdir(parents=True, exist_ok=True)
        with (
            (output / "stdout.log").open("w") as stdout,
            (output / "stderr.log").open("w") as stderr,
            tempfile.TemporaryDirectory(prefix=f"{task['id']}-", dir=workspaces) as tmp,
        ):
            workspace = Path(tmp)
            checkout = workspace / "repo"
            env = os.environ.copy()
            # Do not import code from the caller's editable install / working tree.
            env.pop("PYTHONPATH", None)
            env.update(
                CUDA_VISIBLE_DEVICES=task["gpu"],
                TASK_ID=task["id"],
                TASK_OUTPUT_DIR=str(output),
                TASK_CONFIG=str(config_path),
                TASK_COMMIT=task["commit_sha"],
            )
            for command in (
                [
                    "git",
                    "clone",
                    "--shared",
                    "--no-checkout",
                    "--",
                    str(repo),
                    str(checkout),
                ],
                [
                    "git",
                    "-C",
                    str(checkout),
                    "checkout",
                    "--detach",
                    task["commit_sha"],
                ],
            ):
                code = run_process(command, workspace, env, stdout, stderr, stop)
                if code:
                    raise RuntimeError(f"checkout setup failed (exit {code})")
            if git(checkout, "rev-parse", "HEAD") != task["commit_sha"]:
                raise RuntimeError("checkout does not match the pinned commit")
            # Make src-layout imports prefer the checked-out source.
            env["PYTHONPATH"] = os.pathsep.join([str(checkout / "src"), str(checkout)])
            command = [
                *json.loads(task["runner"]),
                str(checkout / task["script"]),
                "--config",
                str(config_path),
            ]
            metadata.update(command=command, workspace=str(checkout))
            (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            code = run_process(command, checkout, env, stdout, stderr, stop)
            if code:
                error = f"script exited with status {code}"
    except Exception:
        code = code if code != 0 else -1
        error = traceback.format_exc()
        if created_output:
            try:
                with (output / "stderr.log").open("a") as stderr:
                    stderr.write(error)
            except OSError:
                error += "\nFailed to save stderr:\n" + traceback.format_exc()
    finally:
        if created_output:
            metadata.update(
                returncode=code,
                error=error,
                finished=time.time(),
                status="succeeded" if code == 0 else "failed",
            )
            try:
                (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            except OSError:
                code = code if code else -1
                error = (error or "") + "\nFailed to save run metadata:\n"
                error += traceback.format_exc()
    return code, error


def worker(
    queue: Queue,
    repo: Path,
    gpus: list[str],
    outputs: Path,
    workspaces: Path,
    poll: float,
    once: bool,
):
    stop = threading.Event()
    worker_id = uuid.uuid4().hex
    failures: list[Exception] = []

    def shutdown(_signum, _frame):
        stop.set()

    def consume(gpu: str):
        try:
            while not stop.is_set():
                task = queue.claim(socket.gethostname(), gpu, worker_id, outputs)
                if task:
                    print(f"{task['id']} -> GPU {gpu}", flush=True)
                    code, error = execute(task, repo, workspaces, stop)
                    queue.finish(task["id"], worker_id, code, error)
                if once:
                    break
                if task is None:
                    stop.wait(poll)
        except Exception as exc:
            failures.append(exc)
            stop.set()

    previous = {
        sig: signal.signal(sig, shutdown) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        threads = [threading.Thread(target=consume, args=(gpu,)) for gpu in gpus]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if failures:
        raise failures[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("task_queue.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("enqueue")
    submit.add_argument("--repo", type=Path, default=Path.cwd())
    submit.add_argument("--commit", required=True)
    submit.add_argument("--script", required=True)
    submit.add_argument("--config", type=Path, required=True, nargs="+")
    submit.add_argument(
        "--runner",
        default=json.dumps([sys.executable]),
        help='JSON argv prefix, e.g. ["uv", "run", "--locked", "python"]',
    )
    run = commands.add_parser("worker")
    run.add_argument("--repo", type=Path, default=Path.cwd())
    run.add_argument(
        "--gpus", required=True, help="Comma-separated GPU UUIDs or indices"
    )
    run.add_argument("--outputs", type=Path, default=Path("outputs"))
    run.add_argument(
        "--workspaces",
        type=Path,
        default=Path(tempfile.gettempdir()) / "genealogy-tasks",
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
        runner = json.loads(args.runner)
        if not isinstance(runner, list):
            parser.error("--runner must be a JSON array")
        configs = [json.loads(path.read_text()) for path in args.config]
        if not all(isinstance(config, dict) for config in configs):
            parser.error("configs must be JSON objects")
        # Resolve once so a moving branch cannot split a submitted batch.
        sha = git(
            args.repo,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{args.commit}^{{commit}}",
        )
        for config in configs:
            print(queue.enqueue(args.repo, sha, args.script, config, runner))
    elif args.command == "worker":
        gpus = [gpu.strip() for gpu in args.gpus.split(",")]
        if not all(gpus) or len(set(gpus)) != len(gpus) or args.poll <= 0:
            parser.error("provide distinct GPUs and a positive poll interval")
        worker(
            queue,
            args.repo.resolve(),
            gpus,
            args.outputs.resolve(),
            args.workspaces.resolve(),
            args.poll,
            args.once,
        )
    elif args.command == "list":
        print(json.dumps(queue.tasks(), indent=2))
    else:
        queue.recover(args.task_id)


if __name__ == "__main__":
    main()
