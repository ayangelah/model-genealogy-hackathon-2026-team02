"""Frozen per-task execution runtime, independent of SQLite and controller code."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import traceback
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def atomic_json(path: Path, value):
    """Publish a complete durable record, including across controller restarts."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            tmp.unlink(missing_ok=True)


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
                TASK_GITHUB_USER=task.get("github_user") or "",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    args = parser.parse_args()
    state = args.state.resolve()
    with (state / "executor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # A launch acknowledgement can be lost; never duplicate work.
        if (state / "started.json").exists():
            return  # Never retry a started task, even after a crash.
        spec = json.loads((state / "spec.json").read_text())
        if spec["version"] != 1:
            raise ValueError("unsupported executor protocol")
        task = spec["task"]
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        atomic_json(state / "started.json", dict(pid=os.getpid(), started=time.time()))
        code, error = execute(task, Path(spec["repo"]), Path(spec["workspaces"]), stop)
        # execute has reaped task processes and removed its temporary checkout.
        atomic_json(
            state / "result.json",
            dict(
                version=1,
                task_id=task["id"],
                worker=task["worker"],
                returncode=code,
                error=error,
                finished=time.time(),
            ),
        )


if __name__ == "__main__":
    main()
