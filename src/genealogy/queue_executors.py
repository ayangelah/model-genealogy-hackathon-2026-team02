"""Controller side of the versioned, filesystem-only executor protocol."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .task_executor import atomic_json
else:
    from task_executor import atomic_json  # ty: ignore[import-not-found]


class Executors:
    def __init__(self):
        self.children: list[subprocess.Popen] = []
        self.notices: dict[str, str] = {}

    def notice(self, task, message):
        if self.notices.get(task["id"]) != message:
            print(f"{task['id']}: {message}", flush=True)
            self.notices[task["id"]] = message

    def reap(self):
        self.children = [child for child in self.children if child.poll() is None]

    @staticmethod
    def unit(task):
        return f"genealogy-task-{task['id']}.service"

    @staticmethod
    def locked(state):
        with (state / "executor.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False

    @staticmethod
    def unit_state(unit):
        result = subprocess.run(
            ["systemctl", "--user", "show", unit, "--property=LoadState", "--value"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode:
            raise RuntimeError(
                "cannot inspect executor service: " + result.stderr.strip()
            )
        return result.stdout.strip()

    def poll(self, task):
        """Collect results or adopt executors, never retrying started work."""
        if not task.get("executor"):
            self.notice(
                task, "legacy reservation retained; wait for its original controller"
            )
            return None
        spec = json.loads(task["executor"])
        if spec.get("version") != 1 or spec.get("backend") not in (
            "process",
            "systemd",
        ):
            raise ValueError(
                "unsupported executor version/backend; reservation retained"
            )
        state = Path(spec["state_root"]) / task["id"]
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        result_path = state / "result.json"
        if result_path.exists():
            if self.locked(state):
                return None
            result = json.loads(result_path.read_text())
            if (
                result.get("version") != 1
                or result.get("task_id") != task["id"]
                or result.get("worker") != task["worker"]
                or type(result.get("returncode")) is not int
            ):
                raise ValueError("invalid executor result; reservation retained")
            if spec["backend"] == "systemd":
                unit = self.unit(task)
                if self.unit_state(unit) != "not-found":
                    # Kill any descendants that escaped the script's process group
                    # before the controller releases its GPU reservation.
                    subprocess.run(
                        ["systemctl", "--user", "stop", unit],
                        check=True,
                        timeout=40,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    subprocess.run(
                        ["systemctl", "--user", "reset-failed", unit],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
            return result["returncode"], result.get("error")
        if (state / "started.json").exists():
            if not self.locked(state):
                self.notice(
                    task,
                    "executor stopped without a result; "
                    "reservation retained for manual recovery",
                )
            return None
        # A frozen runtime and manifest make task execution independent of code
        # updates and future database migrations. No environment secrets are saved.
        manifest = state / "spec.json"
        if not manifest.exists():
            atomic_json(
                manifest,
                dict(
                    version=1,
                    task=task,
                    repo=spec["repo"],
                    workspaces=spec["workspaces"],
                ),
            )
        runtime = state / "executor.py"
        if not runtime.exists():
            with tempfile.NamedTemporaryFile(dir=state, delete=False) as f:
                tmp = Path(f.name)
                try:
                    f.write(Path(__file__).with_name("task_executor.py").read_bytes())
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(tmp, runtime)
                finally:
                    tmp.unlink(missing_ok=True)
        command = [spec["python"], str(runtime), str(state)]
        if spec["backend"] == "systemd":
            unit = self.unit(task)
            if self.unit_state(unit) != "not-found":
                return None  # Starting, running, or failed: do not launch twice.
            command = [
                "systemd-run",
                "--user",
                "--quiet",
                f"--unit={unit}",
                "--service-type=exec",
                "--remain-after-exit",
                "--property=KillMode=control-group",
                "--property=TimeoutStopSec=30",
                "--property=Restart=no",
                "--property=StandardOutput=journal",
                "--property=StandardError=journal",
                # Inherit values by name, without exposing them in argv or files.
                *[
                    f"--setenv={name}"
                    for name in os.environ
                    if name
                    not in {
                        "CUDA_VISIBLE_DEVICES",
                        "INVOCATION_ID",
                        "JOURNAL_STREAM",
                        "SYSTEMD_EXEC_PID",
                        "NOTIFY_SOCKET",
                    }
                    and not name.startswith(("LISTEN_", "WATCHDOG_"))
                ],
                "--",
                *command,
            ]
            subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=20
            )
        else:
            # Portable backend for CPU tests and controllers outside systemd.
            # Production uses one independent systemd service per task instead.
            with (state / "executor.log").open("a") as log:
                self.children.append(
                    subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        close_fds=True,
                    )
                )
        self.notice(task, f"executor launched ({spec['backend']})")


def executor_spec(database, repo, workspaces, backend):
    return dict(
        version=1,
        backend=backend,
        state_root=str(database.resolve()) + ".executors",
        repo=str(repo.resolve()),
        workspaces=str(workspaces.resolve()),
        python=sys.executable,
    )
