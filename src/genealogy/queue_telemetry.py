"""Controller-owned host telemetry; sampling never blocks task scheduling."""

import csv
import json
import math
import socket
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

GPU_COMMAND = [
    "nvidia-smi",
    "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits",
]


class LiveGPUs:
    """Keep NVML initialized and read telemetry without blocking queue redraws."""

    def __init__(self, interval):
        self.interval = interval
        self.rows = {}
        self.updated = None
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [*GPU_COMMAND, f"--loop-ms={max(1, int(interval * 1000))}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        assert self.process.stdout is not None
        for row in csv.reader(self.process.stdout):
            if len(row) != 5 or not row[0].strip().isdigit():
                continue
            value: dict = dict(
                zip(
                    ("index", "uuid", "compute", "used", "total"),
                    [cell.strip() for cell in row],
                    strict=True,
                )
            )
            with self.lock:
                value["sampled_at"] = time.time()
                self.rows[value["index"]] = value
                self.updated = time.time()

    def snapshot(self):
        with self.lock:
            rows = sorted(self.rows.values(), key=lambda row: int(row["index"]))
            updated = self.updated
        if self.process.poll() is not None:
            notice = "GPU telemetry unavailable (monitor exited; values may be stale)"
        elif updated is None:
            notice = "GPU telemetry loading…"
        elif time.time() - updated > max(10, self.interval * 3):
            notice = "GPU telemetry stale (waiting for monitor)"
        else:
            notice = ""
        return rows, notice

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=2)
        if self.process.stdout:
            self.process.stdout.close()


def cpu_sample():
    values = [
        int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
    ]
    return sum(values), values[3] + values[4]


def cpu_percent(previous, current):
    total = current[0] - previous[0]
    return 100 * (1 - (current[1] - previous[1]) / total) if total > 0 else 0


class TelemetryPublisher:
    """One sampler per controller, with independent bounded SQLite writes."""

    def __init__(self, database, interval=2):
        self.database = database
        self.interval = interval
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.value = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stop.set()
        self.thread.join()

    def save(self, value):
        with self.lock:
            self.value = dict(value)
        try:
            with closing(sqlite3.connect(self.database, timeout=1)) as db:
                with db:
                    db.execute(
                        "INSERT INTO host_telemetry(host, payload) VALUES (?, ?) "
                        "ON CONFLICT(host) DO UPDATE SET payload=excluded.payload",
                        (socket.gethostname(), json.dumps(value)),
                    )
        except sqlite3.Error:
            # A telemetry write must never take the scheduler down. Readers
            # detect old timestamps if storage is temporarily unavailable.
            pass

    def gpu_unavailable_reason(self, gpu, now=None):
        """Admit work when fresh memory and compute readings are both below 10%."""
        now = time.time() if now is None else now
        with self.lock:
            value = self.value
        if not value or value.get("state") != "running":
            return "waiting for GPU telemetry"
        if value.get("notice") or not 0 <= now - value["updated"] <= 5:
            return "GPU telemetry unavailable or stale"
        row = next(
            (row for row in value["gpus"] if gpu in (row["index"], row["uuid"])), None
        )
        if row is None or not 0 <= now - row.get("sampled_at", 0) <= 5:
            return "GPU telemetry missing or stale"
        try:
            memory, total, compute = (
                float(row[key]) for key in ("used", "total", "compute")
            )
        except (KeyError, TypeError, ValueError):
            return "GPU utilization unknown"
        if (
            not all(math.isfinite(value) for value in (memory, total, compute))
            or total <= 0
            or not 0 <= memory <= total
            or not 0 <= compute <= 100
        ):
            return "GPU utilization unknown"
        memory_percent = 100 * memory / total
        if memory_percent >= 10 or compute >= 10:
            return (
                f"GPU in use ({row['used']} MiB, {memory_percent:.1f}% memory, "
                f"{row['compute']}% compute; requires both below 10%)"
            )
        return None

    def run(self):
        monitor = None
        previous = None
        retry_at = 0
        value: dict = dict(gpus=[], cpu="sampling…", gpu_updated=None)
        try:
            while not self.stop.is_set():
                if (
                    monitor is None or monitor.process.poll() is not None
                ) and time.monotonic() >= retry_at:
                    if monitor:
                        monitor.close()
                        monitor = None
                    try:
                        monitor = LiveGPUs(self.interval)
                    except OSError:
                        pass
                    retry_at = time.monotonic() + 30
                if monitor:
                    value["gpus"], value["notice"] = monitor.snapshot()
                    with monitor.lock:
                        value["gpu_updated"] = monitor.updated
                else:
                    value["notice"] = "GPU telemetry unavailable (retrying monitor)"
                try:
                    current = cpu_sample()
                    value["cpu"] = (
                        f"{cpu_percent(previous, current):.1f}%"
                        if previous
                        else "sampling…"
                    )
                    previous = current
                except (OSError, ValueError, IndexError):
                    value["cpu"] = "unavailable"
                value.update(updated=time.time(), state="running")
                self.save(value)
                self.stop.wait(self.interval)
        finally:
            if monitor:
                monitor.close()
            value.update(updated=time.time(), state="stopped")
            self.save(value)
