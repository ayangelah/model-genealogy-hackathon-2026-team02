"""Benchmark queue reads with synthetic history; never touches the live queue."""

import argparse
import json
import socket
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genealogy.queue_watch import read_snapshot  # noqa: E402
from genealogy.task_queue import Queue  # noqa: E402


def timed(function, repeats):
    function()  # warm up OS/SQLite caches
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append((time.perf_counter() - start) * 1000)
    return dict(median_ms=statistics.median(values), samples_ms=values)


def legacy_snapshot(path):
    db = sqlite3.connect(path)
    try:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        return [
            dict(row) for row in db.execute("SELECT * FROM tasks ORDER BY created, id")
        ]
    finally:
        db.close()


def status_write_cycle(queue):
    # Two durable state changes, preserving the seeded dataset for subsequent reads.
    with queue.connect() as db:
        db.execute("UPDATE tasks SET status='succeeded' WHERE id='0'")
        db.commit()
        db.execute("UPDATE tasks SET status='running' WHERE id='0'")


def plan(db, sql, params=()):
    return [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)]


def benchmark(rows, repeats):
    with tempfile.TemporaryDirectory(prefix="queue-sqlite-benchmark-") as folder:
        path = Path(folder) / "synthetic.sqlite3"
        queue = Queue(path)
        host = socket.gethostname()
        with queue.connect() as db:
            db.executemany(
                "INSERT INTO tasks(id, commit_sha, script, config, runner, status, "
                "created, finished, host, gpu, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    (
                        str(i),
                        "a" * 40,
                        "dummy.py",
                        json.dumps({"name": f"task-{i}", "padding": "x" * 1024}),
                        '["python"]',
                        "running"
                        if i < 8
                        else "queued"
                        if i < 40
                        else "failed"
                        if i % 10 == 0
                        else "succeeded",
                        i,
                        i if i >= 40 else None,
                        host,
                        str(i) if i < 8 else None,
                        "synthetic error " + "e" * 2048 if i % 10 == 0 else None,
                    )
                    for i in range(rows)
                ),
            )
            db.execute("DROP INDEX task_status_created")
            db.execute("DROP INDEX task_status_finished")
        with queue.connect() as db:
            db.execute("PRAGMA journal_mode=DELETE")
            before_plan = plan(db, "SELECT * FROM tasks ORDER BY created, id")
        before = timed(lambda: legacy_snapshot(path), repeats)
        before_writes = timed(lambda: status_write_cycle(queue), repeats)
        Queue(path)  # install new indexes and WAL on the same dataset
        after = timed(lambda: read_snapshot(path), repeats)
        after_writes = timed(lambda: status_write_cycle(queue), repeats)
        tasks, counts, _ = read_snapshot(path)
        with queue.connect() as db:
            plans = {
                "counts": plan(
                    db, "SELECT status, COUNT(*) FROM tasks GROUP BY status"
                ),
                "queued": plan(
                    db,
                    "SELECT * FROM tasks WHERE status='queued' "
                    "ORDER BY created,id LIMIT 3",
                ),
                "running": plan(
                    db, "SELECT * FROM tasks WHERE status='running' AND host=?", (host,)
                ),
                "failures": plan(
                    db,
                    "SELECT * FROM tasks WHERE status='failed' "
                    "ORDER BY finished DESC,id DESC LIMIT 3",
                ),
                "reservation": plan(
                    db,
                    "SELECT 1 FROM tasks WHERE status='running' AND host=? AND gpu=?",
                    (host, "0"),
                ),
                "finish": plan(
                    db,
                    "UPDATE tasks SET status='succeeded' "
                    "WHERE id=? AND worker=? AND status='running'",
                    ("0", "worker"),
                ),
            }
            pragmas = {
                name: db.execute(f"PRAGMA {name}").fetchone()[0]
                for name in ("journal_mode", "synchronous")
            }
        return dict(
            rows=rows,
            baseline=before,
            baseline_write_cycle=before_writes,
            optimized_write_cycle=after_writes,
            optimized=after,
            baseline_rows_loaded=rows,
            optimized_rows_loaded=len(tasks),
            counts=counts,
            baseline_plan=before_plan,
            optimized_plans=plans,
            sqlite_version=sqlite3.sqlite_version,
            pragmas=pragmas,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1000, 100000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.rows) < 40:
        parser.error("use at least 40 rows and one repeat")
    results = [benchmark(rows, args.repeats) for rows in args.rows]
    text = json.dumps(results, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
