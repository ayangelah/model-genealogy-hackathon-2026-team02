"""CPU-only restart/update tests; opt in to real user-systemd coverage on Linux."""

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from genealogy.queue_executors import Executors, executor_spec
from genealogy.task_queue import Queue, git

TASK = """import json, os, time
from pathlib import Path
out = Path(os.environ["TASK_OUTPUT_DIR"])
config = json.loads(Path(os.environ["TASK_CONFIG"]).read_text())
with (out / "launches").open("a") as f:
    f.write(str(os.getpid()) + "\\n")
(out / "pid").write_text(str(os.getpid()))
deadline = time.monotonic() + 30
while config.get("wait") and not (out / "release").exists():
    if time.monotonic() > deadline:
        raise RuntimeError("test release timed out")
    time.sleep(.02)
(out / "completed").write_text("done")
"""


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test")
        (self.repo / "task.py").write_text(TASK)
        git(self.repo, "add", "task.py")
        git(self.repo, "commit", "-qm", "CPU fixture")
        self.queue = Queue(self.root / "queue.db")
        self.outputs = self.root / "outputs"
        self.workspaces = self.root / "workspaces"
        self.deployment = self.root / "deployment"
        shutil.copytree(Path(__file__).parents[1] / "src/genealogy", self.deployment)
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        smi = self.fake_bin / "nvidia-smi"
        smi.write_text(
            f"#!{sys.executable}\nimport time\nwhile True:\n"
            " print('0, GPU-0, 0, 4, 80000', flush=True)\n time.sleep(.02)\n"
        )
        smi.chmod(0o755)
        self.env = dict(
            os.environ, PATH=str(self.fake_bin) + os.pathsep + os.environ["PATH"]
        )
        self.processes = []
        self.units = []
        self.addCleanup(self.cleanup_processes)

    def cleanup_processes(self):
        # Always release CPU fixtures before temporary storage is removed.
        for task in self.queue.tasks():
            output = self.outputs / task["id"]
            if output.exists():
                (output / "release").touch()
        for process in self.processes:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
        for unit in self.units:
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
            subprocess.run(
                ["systemctl", "--user", "reset-failed", unit], capture_output=True
            )
        for task in self.queue.tasks():
            if task.get("executor"):
                state = Path(json.loads(task["executor"])["state_root"]) / task["id"]
                deadline = time.monotonic() + 5
                while (state / "executor.lock").exists() and Executors.locked(state):
                    if time.monotonic() > deadline:
                        break
                    time.sleep(0.02)
        for task in self.queue.tasks():
            if (
                task.get("executor")
                and json.loads(task["executor"])["backend"] == "systemd"
            ):
                subprocess.run(
                    ["systemctl", "--user", "stop", Executors.unit(task)],
                    capture_output=True,
                )

    def enqueue(self, wait=False):
        return self.queue.enqueue(
            self.repo,
            "HEAD",
            "task.py",
            {"wait": wait, "estimated_runtime_seconds": 120},
            [sys.executable],
        )

    def command(self, backend="process"):
        return [
            sys.executable,
            str(self.deployment / "task_queue.py"),
            "--db",
            str(self.queue.database),
            "controller",
            "--repo",
            str(self.repo),
            "--gpus",
            "0",
            "--outputs",
            str(self.outputs),
            "--workspaces",
            str(self.workspaces),
            "--poll",
            ".03",
            "--executor",
            backend,
        ]

    def start(self):
        with (self.root / "controller.log").open("a") as log:
            process = subprocess.Popen(
                self.command(), stdout=log, stderr=log, env=self.env
            )
        self.processes.append(process)
        return process

    def wait_for(self, condition):
        deadline = time.monotonic() + 20
        while not condition():
            if time.monotonic() > deadline:
                log = self.root / "controller.log"
                self.fail(log.read_text() if log.exists() else str(self.queue.tasks()))
            time.sleep(0.02)

    def state(self, task_id):
        return Path(str(self.queue.database) + ".executors") / task_id

    def test_graceful_and_hard_restart_keep_task_and_reservation(self):
        first = self.enqueue(wait=True)
        process = self.start()
        output = self.outputs / first
        self.wait_for(lambda: (output / "pid").exists())
        pid = int((output / "pid").read_text())
        frozen = (self.state(first) / "executor.py").read_bytes()
        second = self.enqueue()
        for hard in (False, True):
            process.kill() if hard else process.terminate()
            process.wait(timeout=10)
            os.kill(pid, 0)
            self.assertEqual(
                [t["status"] for t in self.queue.tasks()], ["running", "queued"]
            )
            # Deploy updated queue/runtime source and apply an additive migration.
            with (self.deployment / "task_executor.py").open("a") as f:
                f.write("\n# New deployed runtime; existing executor stays frozen.\n")
            with sqlite3.connect(self.queue.database) as db:
                db.execute(f"ALTER TABLE tasks ADD COLUMN rollout_{int(hard)} TEXT")
            process = self.start()
            time.sleep(0.2)
            self.assertFalse((self.outputs / second / "pid").exists())
            self.assertEqual((self.state(first) / "executor.py").read_bytes(), frozen)
        (output / "release").touch()
        self.wait_for(
            lambda: all(t["status"] == "succeeded" for t in self.queue.tasks())
        )
        self.assertEqual((output / "launches").read_text().splitlines(), [str(pid)])
        self.assertEqual(
            len((self.outputs / second / "launches").read_text().splitlines()), 1
        )
        self.assertEqual(list(self.workspaces.iterdir()), [])

    def test_completion_while_controller_offline_and_database_locked(self):
        task_id = self.enqueue(wait=True)
        process = self.start()
        output = self.outputs / task_id
        self.wait_for(lambda: (output / "pid").exists())
        process.terminate()
        process.wait(timeout=10)
        with sqlite3.connect(self.queue.database) as db:
            db.execute("BEGIN IMMEDIATE")
            (output / "release").touch()
            self.wait_for(lambda: (self.state(task_id) / "result.json").exists())
            self.assertEqual(
                db.execute("SELECT status FROM tasks").fetchone()[0], "running"
            )
        self.start()
        self.wait_for(lambda: self.queue.tasks()[0]["status"] == "succeeded")
        # Even explicitly invoking the frozen executor again cannot rerun a task.
        subprocess.run(
            [
                sys.executable,
                str(self.state(task_id) / "executor.py"),
                str(self.state(task_id)),
            ],
            check=True,
        )
        self.assertEqual(len((output / "launches").read_text().splitlines()), 1)

    def test_restart_between_claim_and_launch(self):
        task_id = self.enqueue()
        spec = executor_spec(self.queue.database, self.repo, self.workspaces, "process")
        self.queue.claim(
            socket.gethostname(), "0", "previous-controller", self.outputs, spec
        )
        self.start()
        self.wait_for(lambda: self.queue.tasks()[0]["status"] == "succeeded")
        self.assertEqual(
            len((self.outputs / task_id / "launches").read_text().splitlines()), 1
        )

    def test_orphan_and_legacy_reservations_are_never_reused(self):
        task_id = self.enqueue()
        spec = executor_spec(self.queue.database, self.repo, self.workspaces, "process")
        task = self.queue.claim(
            socket.gethostname(), "0", "previous", self.outputs, spec
        )
        assert task is not None
        state = self.state(task_id)
        state.mkdir(parents=True)
        (state / "started.json").write_text('{"pid": 999999}')
        manager = Executors()
        with patch("genealogy.queue_executors.subprocess.Popen") as launch:
            self.assertIsNone(manager.poll(task))
            task["executor"] = None
            self.assertIsNone(manager.poll(task))
            launch.assert_not_called()
        self.enqueue()
        self.assertIsNone(
            self.queue.claim(socket.gethostname(), "0", "new", self.outputs, spec)
        )

    @unittest.skipUnless(
        os.environ.get("GENEALOGY_TEST_SYSTEMD") == "1", "requires user systemd"
    )
    def test_real_systemd_controller_restart_preserves_executor_cgroup(self):
        task_id = self.enqueue(wait=True)
        unit = f"genealogy-test-controller-{uuid.uuid4().hex}.service"
        self.units.append(unit)
        subprocess.run(
            [
                "systemd-run",
                "--user",
                "--quiet",
                f"--unit={unit}",
                "--service-type=exec",
                "--setenv=PATH",
                "--property=KillMode=mixed",
                "--",
                *self.command("systemd"),
            ],
            check=True,
            env=self.env,
        )
        output = self.outputs / task_id
        self.wait_for(lambda: (output / "pid").exists())
        pid = int((output / "pid").read_text())
        second = self.enqueue()
        subprocess.run(["systemctl", "--user", "restart", unit], check=True, timeout=15)
        os.kill(pid, 0)
        self.assertEqual(
            [t["status"] for t in self.queue.tasks()], ["running", "queued"]
        )
        self.assertFalse((self.outputs / second / "pid").exists())
        (output / "release").touch()
        self.wait_for(
            lambda: all(t["status"] == "succeeded" for t in self.queue.tasks())
        )
        self.assertEqual((output / "launches").read_text().splitlines(), [str(pid)])
        self.assertEqual(list(self.workspaces.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
