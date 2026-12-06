import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from genealogy.task_queue import (
    Queue,
    controller_lock,
    execute,
    git,
    run_process,
    worker,
)

SCRIPT = """import argparse, json, os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--config')
a = p.parse_args()
c = json.loads(Path(a.config).read_text())
Path(os.environ['TASK_OUTPUT_DIR'], 'artifact.json').write_text(json.dumps({
    'version': 'pinned', 'gpu': os.environ['CUDA_VISIBLE_DEVICES'], 'config': c,
    'cwd': os.getcwd(), 'commit': os.environ['TASK_COMMIT']}))
print('hello from pinned commit')
print('error stream', file=__import__('sys').stderr)
if c.get('oom'):
    # Simulate the uncaught CUDA exception at the subprocess boundary, without
    # allocating GPU memory or importing torch in this standard-library test.
    class OutOfMemoryError(RuntimeError):
        pass
    raise OutOfMemoryError('CUDA out of memory. Tried to allocate 1.00 GiB')
raise SystemExit(c.get('exit', 0))
"""


class TaskQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test")
        (self.repo / "task.py").write_text(SCRIPT)
        git(self.repo, "add", "task.py")
        git(self.repo, "commit", "-qm", "pinned")
        self.sha = git(self.repo, "rev-parse", "HEAD")
        self.queue = Queue(self.root / "queue.db")
        self.outputs = self.root / "outputs"
        self.workspaces = self.root / "workspaces"

        idle = patch(
            "genealogy.task_queue.TelemetryPublisher.gpu_unavailable_reason",
            return_value=None,
        )
        idle.start()
        self.addCleanup(idle.stop)
        # Subprocess controller tests use CPU-only scripts and synthetic telemetry.
        fake_bin = self.root / "bin"
        fake_bin.mkdir()
        fake_smi = fake_bin / "nvidia-smi"
        fake_smi.write_text(
            f"#!{sys.executable}\nimport time\nwhile True:\n"
            " print('0, GPU-0, 0, 0, 80000', flush=True)\n"
            " print('1, GPU-1, 0, 0, 80000', flush=True)\n time.sleep(.05)\n"
        )
        fake_smi.chmod(0o755)
        env = patch.dict(
            os.environ, PATH=str(fake_bin) + os.pathsep + os.environ["PATH"]
        )
        env.start()
        self.addCleanup(env.stop)

    def test_experiment_priority_existing_future_and_reservations(self):
        running = self.enqueue()
        self.queue.claim("host", "0", "running", self.outputs)
        ordinary = self.enqueue()
        preferred = self.enqueue({"experiment_root": "/experiment"})
        self.queue.set_experiment_priority("/experiment", 1, "User requested first")
        self.assertIsNone(self.queue.claim("host", "0", "new", self.outputs))
        task = self.queue.claim("host", "1", "new", self.outputs)
        self.assertEqual(task["id"], preferred)
        self.queue.finish(preferred, "new", 0, None)
        future = self.enqueue({"experiment_root": "/experiment"})
        self.assertEqual(
            self.queue.claim("host", "1", "next", self.outputs)["id"], future
        )
        self.queue.finish(future, "next", 0, None)
        self.assertEqual(
            self.queue.claim("host", "1", "ordinary", self.outputs)["id"], ordinary
        )
        self.queue.finish(running, "running", 0, None)

    def test_controller_skips_busy_gpu_and_leaves_excess_work_queued(self):
        self.enqueue()
        self.enqueue()
        with patch(
            "genealogy.task_queue.TelemetryPublisher.gpu_unavailable_reason",
            side_effect=lambda gpu: "GPU in use (100 MiB, 0% compute)"
            if gpu == "0"
            else None,
        ):
            worker(
                self.queue,
                self.repo,
                ["0", "1"],
                self.outputs,
                self.workspaces,
                0.01,
                once=True,
            )
        rows = self.queue.tasks()
        self.assertEqual([r["status"] for r in rows], ["succeeded", "queued"])
        self.assertEqual(rows[0]["gpu"], "1")
        self.assertIsNone(rows[1]["gpu"])

    def enqueue(self, config=None):
        return self.queue.enqueue(
            self.repo,
            self.sha,
            "task.py",
            {"estimated_runtime_seconds": 120, **(config or {})},
            [sys.executable],
        )

    def test_estimates_required_and_lane_capacity(self):
        for seconds in (None, True, 0, -1, "60", float("inf"), float("nan")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                self.enqueue({"estimated_runtime_seconds": seconds})
        for seconds, count in ((3599, 3), (3600, 7)):
            with self.assertRaises(ValueError):
                self.enqueue({"estimated_runtime_seconds": seconds, "gpu_count": count})

    def test_approved_short_estimate_can_use_long_lane(self):
        config = dict(estimated_runtime_seconds=1800, gpu_count=4,
                      scheduling_lane="long", scheduling_lane_approval="User approved four GPUs")
        task_id = self.enqueue(config)
        self.assertIsNone(self.queue.claim(
            "host", "0", "worker", self.outputs,
            available_gpus=["1", "2", "3", "4", "5"], fast_gpus=["0", "1"],
        ))
        self.assertIsNone(self.queue.claim(
            "host", "2", "worker", self.outputs,
            available_gpus=["0", "1", "3", "4"], fast_gpus=["0", "1"],
        ))
        task = self.queue.claim(
            "host", "2", "worker", self.outputs,
            available_gpus=["0", "1", "3", "4", "5"], fast_gpus=["0", "1"],
        )
        self.assertEqual(task["id"], task_id)
        self.assertEqual(task["gpu"], "2,3,4,5")
        self.assertEqual(json.loads(task["config"])["estimated_runtime_seconds"], 1800)

    def test_lane_override_requires_approval_and_retains_capacity(self):
        for approval in (None, "", "  ", True, 1):
            with self.subTest(approval=approval), self.assertRaises(ValueError):
                self.enqueue(dict(estimated_runtime_seconds=1800, gpu_count=4,
                                  scheduling_lane="long", scheduling_lane_approval=approval))
        for lane, count in (("fast", 1), ("other", 4), ("long", 7)):
            with self.subTest(lane=lane, count=count), self.assertRaises(ValueError):
                self.enqueue(dict(estimated_runtime_seconds=1800, gpu_count=count,
                                  scheduling_lane=lane, scheduling_lane_approval="Approved"))

    def test_lanes_boundary_one_way_borrowing_and_legacy(self):
        slow = self.enqueue({"estimated_runtime_seconds": 3600})
        fast = self.enqueue({"estimated_runtime_seconds": 3599, "gpu_count": 2})

        def claim(gpu, available):
            return self.queue.claim(
                "host",
                gpu,
                "worker",
                self.outputs,
                available_gpus=available,
                fast_gpus=["0", "1"],
            )

        task = claim("0", ["1", "2", "3"])
        self.assertEqual(task["id"], fast)
        self.assertEqual(task["gpu"], "0,1")
        self.assertEqual(claim("2", ["3"])["id"], slow)
        self.queue.finish(fast, "worker", 0, None)
        legacy = self.enqueue()
        with self.queue.connect() as db:
            db.execute("UPDATE tasks SET config='{}' WHERE id=?", (legacy,))
        self.assertIsNone(claim("0", ["1", "3"]))
        self.assertEqual(claim("3", ["0", "1"])["id"], legacy)

    def test_fast_tasks_can_use_slow_and_mixed_gpus(self):
        for first, available, expected in [
            ("2", ["3"], "2,3"),
            ("0", ["2"], "0,2"),
        ]:
            fast = self.enqueue({"estimated_runtime_seconds": 200, "gpu_count": 2})
            task = self.queue.claim(
                "host", first, "worker", self.outputs,
                available_gpus=available, fast_gpus=["0", "1"],
            )
            self.assertEqual(task["id"], fast)
            self.assertEqual(task["gpu"], expected)
            self.queue.finish(fast, "worker", 0, None)

    def test_slow_tasks_cannot_reserve_fast_gpus(self):
        slow = self.enqueue({"estimated_runtime_seconds": 3600, "gpu_count": 2})
        self.assertIsNone(self.queue.claim(
            "host", "2", "worker", self.outputs,
            available_gpus=["0", "1"], fast_gpus=["0", "1"],
        ))
        task = self.queue.claim(
            "host", "2", "worker", self.outputs,
            available_gpus=["0", "1", "3"], fast_gpus=["0", "1"],
        )
        self.assertEqual(task["id"], slow)
        self.assertEqual(task["gpu"], "2,3")

    def test_username_persisted_and_legacy_schema_migrates(self):
        legacy = self.root / "legacy.db"
        from genealogy.task_queue import SCHEMA

        with sqlite3.connect(legacy) as db:
            db.executescript(SCHEMA)
        queue = Queue(legacy)
        queue.enqueue(
            self.repo,
            self.sha,
            "task.py",
            {"estimated_runtime_seconds": 120},
            [sys.executable],
            "test-user",
        )
        self.assertEqual(queue.tasks()[0]["github_user"], "test-user")
        self.assertEqual(Queue(legacy).tasks()[0]["github_user"], "test-user")
        with self.assertRaises(ValueError):
            queue.enqueue(
                self.repo,
                self.sha,
                "task.py",
                {"estimated_runtime_seconds": 120},
                [sys.executable],
                "bad\nuser",
            )

    def test_atomic_claims_and_gpu_reservations(self):
        for _ in range(12):
            self.enqueue()
        with ThreadPoolExecutor(max_workers=8) as pool:
            claimed = list(
                pool.map(
                    lambda i: self.queue.claim(
                        "host", str(i % 4), str(i), self.outputs
                    ),
                    range(16),
                )
            )
        tasks = [task for task in claimed if task]
        self.assertEqual(len(tasks), 4)
        self.assertEqual(len({task["id"] for task in tasks}), 4)
        task = tasks[0]
        with self.assertRaises(RuntimeError):
            self.queue.finish(task["id"], "wrong-worker", 0, None)
        self.queue.finish(task["id"], task["worker"], 0, None)
        self.assertIsNotNone(self.queue.claim("host", task["gpu"], "new", self.outputs))

    def test_multi_gpu_claim_is_atomic_and_delivered_to_executor(self):
        first = self.enqueue({"gpu_count": 2})
        self.enqueue()
        self.assertIsNone(self.queue.claim("host", "0", "w", self.outputs))
        task = self.queue.claim(
            "host", "0", "w", self.outputs, available_gpus=["0", "1"]
        )
        assert task is not None
        self.assertEqual(task["id"], first)
        self.assertEqual(task["gpu"], "0,1")
        self.assertIsNone(self.queue.claim("host", "1", "other", self.outputs))
        code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.assertEqual((code, error), (0, None))
        artifact = json.loads((self.outputs / first / "artifact.json").read_text())
        self.assertEqual(artifact["gpu"], "0,1")
        self.queue.finish(first, "w", 0, None)
        self.assertIsNotNone(self.queue.claim("host", "1", "new", self.outputs))

    def test_multi_gpu_controller_skips_busy_partner(self):
        self.enqueue({"gpu_count": 2})
        with patch(
            "genealogy.task_queue.TelemetryPublisher.gpu_unavailable_reason",
            side_effect=lambda gpu: "GPU in use" if gpu == "1" else None,
        ):
            worker(
                self.queue,
                self.repo,
                ["0", "1", "2"],
                self.outputs,
                self.workspaces,
                0.01,
                once=True,
            )
        task = self.queue.tasks()[0]
        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["gpu"], "0,2")

    def test_multi_gpu_overlapping_claims(self):
        for _ in range(4):
            self.enqueue({"gpu_count": 2})
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = list(
                pool.map(
                    lambda i: self.queue.claim(
                        "host",
                        str(i),
                        str(i),
                        self.outputs,
                        available_gpus=["0", "1", "2", "3"],
                    ),
                    range(4),
                )
            )
        assigned = [d for t in tasks if t for d in t["gpu"].split(",")]
        self.assertEqual(len(assigned), 4)
        self.assertEqual(len(set(assigned)), 4)
        for value in (0, -1, 9, True, "2"):
            with self.assertRaises(ValueError):
                self.enqueue({"gpu_count": value})

    def test_pinned_checkout_config_logs_artifacts_and_cleanup(self):
        task_id = self.enqueue({"value": 42})
        (self.repo / "task.py").write_text('raise RuntimeError("wrong commit")')
        git(self.repo, "commit", "-qam", "new head")
        (self.repo / "task.py").write_text('raise RuntimeError("dirty tree")')
        task = self.queue.claim("host", "GPU-test", "worker", self.outputs)
        assert task is not None
        code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.assertEqual((code, error), (0, None))
        self.queue.finish(task_id, "worker", code, error)
        output = self.outputs / task_id
        artifact = json.loads((output / "artifact.json").read_text())
        self.assertEqual(artifact["version"], "pinned")
        self.assertEqual(artifact["gpu"], "GPU-test")
        self.assertEqual(artifact["commit"], self.sha)
        self.assertEqual(
            artifact["config"], {"value": 42, "estimated_runtime_seconds": 120}
        )
        self.assertIn(task_id, artifact["cwd"])
        self.assertFalse(Path(artifact["cwd"]).exists())
        self.assertIn("hello from pinned commit", (output / "stdout.log").read_text())
        self.assertIn("error stream", (output / "stderr.log").read_text())
        self.assertEqual(json.loads((output / "run.json").read_text())["returncode"], 0)
        self.assertEqual(self.queue.tasks()[0]["status"], "succeeded")
        self.assertIn("dirty tree", (self.repo / "task.py").read_text())

    def test_failure_and_recovery(self):
        task_id = self.enqueue({"exit": 7})
        task = self.queue.claim("host", "0", "worker", self.outputs)
        assert task is not None
        code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.assertEqual(code, 7)
        self.queue.finish(task_id, "worker", code, error)
        self.assertEqual(self.queue.tasks()[0]["status"], "failed")
        abandoned = self.enqueue()
        self.queue.claim("host", "0", "dead-worker", self.outputs)
        self.assertIsNone(
            Queue(self.root / "queue.db").claim(
                "host", "0", "replacement", self.outputs
            )
        )
        self.queue.recover(abandoned)
        self.assertEqual(self.queue.tasks()[1]["status"], "failed")

    def test_setup_error_is_saved(self):
        task_id = self.enqueue()
        task = self.queue.claim("host", "0", "worker", self.outputs)
        assert task is not None
        code, error = execute(
            task, self.root / "missing", self.workspaces, threading.Event()
        )
        self.assertNotEqual(code, 0)
        self.assertIn("checkout setup failed", error)
        self.assertIn(
            "does not exist", (self.outputs / task_id / "stderr.log").read_text()
        )
        self.assertEqual(list(self.workspaces.iterdir()), [])

    def test_worker_runs_one_task_per_gpu(self):
        self.enqueue()
        self.enqueue()
        worker(
            self.queue, self.repo, ["0", "1"], self.outputs, self.workspaces, 0.1, True
        )
        tasks = self.queue.tasks()
        self.assertEqual([task["status"] for task in tasks], ["succeeded", "succeeded"])
        self.assertEqual({task["gpu"] for task in tasks}, {"0", "1"})

    def test_existing_outputs_are_not_overwritten(self):
        task_id = self.enqueue()
        task = self.queue.claim("host", "0", "worker", self.outputs)
        assert task is not None
        output = self.outputs / task_id
        output.mkdir(parents=True)
        (output / "run.json").write_text("original")
        code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.assertNotEqual(code, 0)
        self.assertIn("FileExistsError", error)
        self.assertEqual((output / "run.json").read_text(), "original")

    def test_interrupt_terminates_task_process(self):
        stop = threading.Event()
        timer = threading.Timer(1, stop.set)
        timer.start()
        try:
            with (self.root / "process.log").open("w") as log:
                with self.assertRaises(InterruptedError):
                    run_process(
                        [
                            sys.executable,
                            "-c",
                            "import os,time; print(os.getpid(), flush=True); "
                            "time.sleep(60)",
                        ],
                        self.repo,
                        os.environ.copy(),
                        log,
                        log,
                        stop,
                    )
        finally:
            timer.cancel()
        pid = int((self.root / "process.log").read_text().strip())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_output_write_failure_is_recorded_in_database(self):
        task_id = self.enqueue()
        task = self.queue.claim("host", "0", "worker", self.outputs)
        assert task is not None
        with patch.object(Path, "write_text", side_effect=OSError("disk full")):
            code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.queue.finish(task_id, "worker", code, error)
        task = self.queue.tasks()[0]
        self.assertEqual(task["status"], "failed")
        self.assertNotEqual(task["returncode"], 0)
        self.assertIn("disk full", task["error"])
        self.assertIn("Failed to save run metadata", task["error"])
        self.assertIsNotNone(task["finished"])

    def test_log_open_failure_is_recorded_in_database(self):
        task_id = self.enqueue()
        task = self.queue.claim("host", "0", "worker", self.outputs)
        assert task is not None
        with patch.object(Path, "open", side_effect=OSError("output unavailable")):
            code, error = execute(task, self.repo, self.workspaces, threading.Event())
        self.queue.finish(task_id, "worker", code, error)
        task = self.queue.tasks()[0]
        self.assertEqual(task["status"], "failed")
        self.assertIn("Failed to save stderr", task["error"])
        self.assertIn("output unavailable", task["error"])

    def test_queue_import_does_not_load_model_dependencies(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import genealogy.task_queue,sys; "
                "assert 'nnterp' not in sys.modules; "
                "assert 'torch' not in sys.modules",
            ],
            check=True,
        )

    def test_cli_worker_continues_after_failure(self):
        base = [
            sys.executable,
            "-m",
            "genealogy.task_queue",
            "--db",
            str(self.queue.database),
        ]
        config_paths = []
        for i, config in enumerate(({"exit": 7}, {"oom": True}, {"exit": 0})):
            path = self.root / f"config-{i}.json"
            path.write_text(json.dumps({"estimated_runtime_seconds": 120, **config}))
            config_paths.append(str(path))
        ids = subprocess.check_output(
            [
                *base,
                "enqueue",
                "--github-user",
                "test-user",
                "--repo",
                str(self.repo),
                "--commit",
                self.sha,
                "--script",
                "task.py",
                "--config",
                *config_paths,
            ],
            text=True,
        ).splitlines()
        process = subprocess.Popen(
            [
                *base,
                "worker",
                "--repo",
                str(self.repo),
                "--gpus",
                "0",
                "--outputs",
                str(self.outputs),
                "--workspaces",
                str(self.workspaces),
                "--poll",
                "0.05",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 15
            while any(t["status"] in ("queued", "running") for t in self.queue.tasks()):
                self.assertIsNone(process.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
        finally:
            process.terminate()
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        self.assertEqual(process.returncode, 0, (stdout, stderr))
        tasks = json.loads(subprocess.check_output([*base, "list"], text=True))
        self.assertEqual([task["id"] for task in tasks], ids)
        self.assertEqual(
            [task["status"] for task in tasks], ["failed", "failed", "succeeded"]
        )
        self.assertEqual(len({task["gpu"] for task in tasks}), 1)
        oom_output = self.outputs / ids[1]
        self.assertIn(
            "OutOfMemoryError: CUDA out of memory",
            (oom_output / "stderr.log").read_text(),
        )
        self.assertNotEqual(tasks[1]["returncode"], 0)
        self.assertEqual(list(self.workspaces.iterdir()), [])
        for task in tasks:
            output = self.outputs / task["id"]
            metadata = json.loads((output / "run.json").read_text())
            self.assertEqual(metadata["status"], task["status"])
            self.assertEqual(metadata["returncode"], task["returncode"])
            self.assertTrue((output / "artifact.json").exists())

    def test_controller_lock_excludes_duplicates_and_releases(self):
        with controller_lock(self.queue.database):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                with controller_lock(self.queue.database):
                    self.fail("duplicate controller acquired lock")
        with controller_lock(self.queue.database):
            pass

    def test_idle_controller_accepts_later_tasks_and_preserves_work_on_shutdown(self):
        script = self.repo / "task.py"
        script.write_text(
            SCRIPT.replace(
                "raise SystemExit",
                "__import__('time').sleep(c.get('sleep', 0))\nraise SystemExit",
            )
        )
        git(self.repo, "commit", "-qam", "support sleep")
        self.sha = git(self.repo, "rev-parse", "HEAD")
        command = [
            sys.executable,
            "-m",
            "genealogy.task_queue",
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
            "0.05",
        ]
        log_path = self.root / "controller.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 15
                while "watching" not in log_path.read_text():
                    self.assertIsNone(process.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                duplicate = subprocess.run(
                    command, capture_output=True, text=True, timeout=5
                )
                self.assertNotEqual(duplicate.returncode, 0)
                self.assertIn("already running", duplicate.stderr)
                self.enqueue()
                while self.queue.tasks()[0]["status"] != "succeeded":
                    self.assertIsNone(process.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                # The same controller stays alive and accepts another submission.
                task_id = self.enqueue({"sleep": 1})
                while not (self.outputs / task_id / "artifact.json").exists():
                    self.assertIsNone(process.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
        self.assertEqual(process.returncode, 0, log_path.read_text())
        self.assertEqual(
            [t["status"] for t in self.queue.tasks()], ["succeeded", "running"]
        )
        with controller_lock(self.queue.database):
            pass
        # A replacement adopts the reservation and collects the executor's result.
        subprocess.run(
            [*command, "--once"], check=True, capture_output=True, timeout=10
        )
        self.assertEqual(
            [t["status"] for t in self.queue.tasks()], ["succeeded", "succeeded"]
        )
        self.assertEqual(list(self.workspaces.iterdir()), [])
        metadata = json.loads((self.outputs / task_id / "run.json").read_text())
        self.assertEqual(metadata["status"], "succeeded")

    def test_validation(self):
        for script in ("../task.py", "/task.py", "missing.py"):
            with self.assertRaises(ValueError):
                self.queue.enqueue(self.repo, self.sha, script, {}, [sys.executable])
        with self.assertRaises(subprocess.CalledProcessError):
            self.queue.enqueue(
                self.repo,
                "missing-commit",
                "task.py",
                {"estimated_runtime_seconds": 120},
                [sys.executable],
            )


if __name__ == "__main__":
    unittest.main()
