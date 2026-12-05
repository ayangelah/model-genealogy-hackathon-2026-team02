import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from genealogy.queue_watch import cpu_percent, read_tasks, render
from genealogy.task_queue import Queue


class WatchTests(unittest.TestCase):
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
        self.assertIn("42 / 80", output)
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
