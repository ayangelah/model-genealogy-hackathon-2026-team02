"""Query correctness and contention regression tests (no GPU jobs)."""

import socket
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from genealogy.queue_watch import read_snapshot, render
from genealogy.task_queue import Queue


class SQLiteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "queue.db"
        self.queue = Queue(self.database)

    def seed(self):
        with self.queue.connect() as db:
            db.executemany(
                "INSERT INTO tasks(id,commit_sha,script,config,runner,status,created,"
                "finished,host,gpu) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    (
                        str(i),
                        "a" * 40,
                        "task.py",
                        "{}",
                        '["python"]',
                        "running"
                        if i < 2
                        else "queued"
                        if i < 12
                        else "failed"
                        if i % 10 == 0
                        else "succeeded",
                        i,
                        i if i >= 12 else None,
                        socket.gethostname() if i == 0 else "other-host",
                        str(i),
                    )
                    for i in range(200)
                ),
            )

    def test_summary_counts_and_rows_match_full_history(self):
        self.seed()
        tasks, counts, telemetry = read_snapshot(self.database)
        self.assertEqual(counts, dict(running=2, queued=10, failed=18, succeeded=170))
        self.assertEqual(
            [t["id"] for t in tasks if t["status"] == "queued"], ["2", "3", "4"]
        )
        self.assertEqual(
            [t["id"] for t in tasks if t["status"] == "failed"], ["190", "180", "170"]
        )
        self.assertEqual([t["id"] for t in tasks if t["status"] == "running"], ["0"])
        self.assertEqual(len(tasks), 7)
        self.assertIsNone(telemetry)
        self.assertEqual(
            render(tasks, [], "0%", now=250, counts=counts),
            render(self.queue.tasks(), [], "0%", now=250),
        )

    def test_wal_reader_does_not_block_writer_and_keeps_snapshot(self):
        with closing(sqlite3.connect(self.database, timeout=0.05)) as reader:
            reader.execute("BEGIN")
            self.assertEqual(
                reader.execute("SELECT count(*) FROM tasks").fetchone()[0], 0
            )
            self.seed()  # must commit even though a read snapshot is open
            self.assertEqual(
                reader.execute("SELECT count(*) FROM tasks").fetchone()[0], 0
            )
            reader.rollback()
            self.assertEqual(
                reader.execute("SELECT count(*) FROM tasks").fetchone()[0], 200
            )
        with self.queue.connect() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("PRAGMA synchronous").fetchone()[0], 2)

    def test_empty_claim_and_existing_schema_do_not_take_writer_lock(self):
        real_connect = sqlite3.connect

        # Short timeouts make a regression fail promptly instead of hanging 30s.
        def fast_connect(*args, **kwargs):
            kwargs["timeout"] = 0.05
            return real_connect(*args, **kwargs)

        with closing(real_connect(self.database)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            with patch(
                "genealogy.task_queue.sqlite3.connect", side_effect=fast_connect
            ):
                Queue(self.database)
                self.assertIsNone(
                    self.queue.claim("host", "0", "worker", Path(self.temp.name))
                )
            writer.rollback()

    def test_hot_queries_use_indexes_without_sorting_history(self):
        queries = [
            (
                "SELECT * FROM tasks WHERE status='queued' ORDER BY created,id LIMIT 3",
                (),
            ),
            (
                "SELECT * FROM tasks WHERE status='failed' "
                "ORDER BY finished DESC,id DESC LIMIT 3",
                (),
            ),
            ("SELECT * FROM tasks WHERE status='running' AND host=?", ("host",)),
            (
                "SELECT 1 FROM tasks WHERE status='running' AND host=? AND gpu=?",
                ("host", "0"),
            ),
            (
                "UPDATE tasks SET status='succeeded' "
                "WHERE id=? AND worker=? AND status='running'",
                ("task", "worker"),
            ),
        ]
        with self.queue.connect() as db:
            for sql, params in queries:
                with self.subTest(sql=sql):
                    plan = " ".join(
                        row[3]
                        for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)
                    )
                    self.assertIn("INDEX", plan)
                    self.assertNotIn("TEMP B-TREE", plan)
                    self.assertNotIn("SCAN tasks", plan)
            plan = " ".join(
                row[3]
                for row in db.execute(
                    "EXPLAIN QUERY PLAN SELECT status,COUNT(*) FROM tasks "
                    "GROUP BY status"
                )
            )
            self.assertIn("COVERING INDEX", plan)
            self.assertNotIn("TEMP B-TREE", plan)


if __name__ == "__main__":
    unittest.main()
