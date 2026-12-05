import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from genealogy.queue_telemetry import LiveGPUs, TelemetryPublisher, cpu_percent
from genealogy.queue_watch import cached_telemetry, read_snapshot, read_tasks, render
from genealogy.task_queue import Queue


class WatchTests(unittest.TestCase):
    def test_slow_gpu_startup_does_not_block_snapshot_and_monitor_is_reaped(self):
        command = [
            sys.executable,
            "-u",
            "-c",
            "import time; time.sleep(1); "
            "print('0, GPU-test, 25, 42, 80', flush=True); time.sleep(60)",
        ]
        with patch("genealogy.queue_telemetry.GPU_COMMAND", command):
            monitor = LiveGPUs(2)
        try:
            rows, notice = monitor.snapshot()
            self.assertEqual(rows, [])
            self.assertIn("loading", notice)
            deadline = time.monotonic() + 5
            while not rows and time.monotonic() < deadline:
                time.sleep(0.02)
                rows, notice = monitor.snapshot()
            self.assertEqual(rows[0]["uuid"], "GPU-test")
            self.assertEqual(notice, "")
        finally:
            monitor.close()
        self.assertIsNotNone(monitor.process.poll())
        self.assertFalse(monitor.thread.is_alive())

    def test_controller_publishes_cache_and_watcher_detects_stopped_and_stale(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "queue.sqlite3"
            Queue(path)
            with patch("genealogy.queue_telemetry.LiveGPUs", side_effect=OSError):
                with TelemetryPublisher(path, interval=0.02):
                    deadline = time.monotonic() + 3
                    value = None
                    while value is None and time.monotonic() < deadline:
                        _, _, value = read_snapshot(path)
                        time.sleep(0.01)
                    assert value is not None
                    self.assertEqual(value["state"], "running")
                    self.assertIn(
                        "stale", cached_telemetry(value, now=value["updated"] + 20)[2]
                    )
                _, _, stopped = read_snapshot(path)
                self.assertEqual(stopped["state"], "stopped")
                self.assertIn("stale", cached_telemetry(stopped)[2])
            self.assertIn("unavailable", cached_telemetry(None)[2])

    def test_admission_rejects_busy_unknown_and_stale_gpu_readings(self):
        publisher = TelemetryPublisher(Path("/unused"))
        self.assertIsNotNone(publisher.gpu_unavailable_reason("0", now=100))
        publisher.value = dict(
            state="running",
            updated=100,
            notice="",
            gpus=[
                dict(
                    index="0",
                    uuid="GPU-test",
                    used="0",
                    total="80000",
                    compute="0",
                    sampled_at=100,
                )
            ],
        )
        self.assertIsNone(publisher.gpu_unavailable_reason("0", now=100))
        self.assertIsNone(publisher.gpu_unavailable_reason("GPU-test", now=100))
        self.assertIsNotNone(publisher.gpu_unavailable_reason("1", now=100))
        self.assertIsNotNone(publisher.gpu_unavailable_reason("0", now=106))
        row = publisher.value["gpus"][0]
        for used, compute in [("4", "0"), ("7999", "9.9"), ("0", "1")]:
            with self.subTest(used=used, compute=compute):
                row.update(used=used, compute=compute)
                self.assertIsNone(publisher.gpu_unavailable_reason("0", now=100))
        for used, total, compute in [
            ("8000", "80000", "0"),
            ("0", "80000", "10"),
            ("8001", "80000", "9"),
            ("1", "80000", "11"),
            ("N/A", "80000", "0"),
            ("0", "N/A", "0"),
            ("0", "0", "0"),
            ("nan", "80000", "0"),
            ("0", "inf", "0"),
            ("0", "80000", "nan"),
            ("-1", "80000", "0"),
            ("0", "80000", "-1"),
        ]:
            with self.subTest(used=used, total=total, compute=compute):
                row.update(used=used, total=total, compute=compute)
                self.assertIsNotNone(publisher.gpu_unavailable_reason("0", now=100))
        row.pop("total")
        self.assertIsNotNone(publisher.gpu_unavailable_reason("0", now=100))
        row.update(total="80000")
        row.update(used="0", compute="0", sampled_at=90)
        self.assertIsNotNone(publisher.gpu_unavailable_reason("0", now=100))

    def test_missing_database_is_not_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "absent.sqlite3"
            with self.assertRaises(sqlite3.Error):
                read_tasks(path)
            self.assertFalse(path.exists())

    def test_eight_gpus_assignment_username_and_runtime(self):
        gpus = [
            dict(index=str(i), uuid=f"GPU-{i}", compute="25", used="42", total="80")
            for i in range(8)
        ]
        task = dict(
            id="123456789",
            script="train.py",
            config="{}",
            status="running",
            host="server",
            gpu="GPU-3",
            started=100,
            github_user="alice",
        )
        with patch("genealogy.queue_watch.socket.gethostname", return_value="server"):
            output = render([task], gpus, "10%", now=165)
        self.assertIn("00:01:05", output)
        self.assertIn("alice", output)
        self.assertIn("12345678 train.py", output)
        self.assertEqual(output.count("no queue task"), 7)
        self.assertIn("52.5%", output)
        task["host"] = "another-server"
        with patch("genealogy.queue_watch.socket.gethostname", return_value="server"):
            self.assertEqual(render([task], gpus, "10%").count("no queue task"), 8)

    def test_read_is_read_only_and_cpu_delta(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "queue.sqlite3"
            Queue(path)
            before = path.read_bytes()
            self.assertEqual(read_tasks(path), [])
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(cpu_percent((100, 80), (200, 130)), 50)
