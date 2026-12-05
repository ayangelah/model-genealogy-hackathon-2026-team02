"""Read-only terminal view of the SQLite queue and local NVIDIA GPUs."""

import argparse
import csv
import io
import math
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path


def read_tasks(database):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    ) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(row) for row in db.execute("SELECT * FROM tasks ORDER BY created, id")
        ]


def command_output(command):
    return subprocess.check_output(
        command, text=True, stderr=subprocess.DEVNULL, timeout=30
    )


GPU_COMMAND = [
    "nvidia-smi",
    "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits",
]


def gpu_rows():
    output = command_output(GPU_COMMAND)
    return [
        dict(
            zip(
                ("index", "uuid", "compute", "used", "total"),
                [cell.strip() for cell in row],
                strict=True,
            )
        )
        for row in csv.reader(io.StringIO(output))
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
            value = dict(
                zip(
                    ("index", "uuid", "compute", "used", "total"),
                    [cell.strip() for cell in row],
                    strict=True,
                )
            )
            with self.lock:
                self.rows[value["index"]] = value
                self.updated = time.monotonic()

    def snapshot(self):
        with self.lock:
            rows = sorted(self.rows.values(), key=lambda row: int(row["index"]))
            updated = self.updated
        if self.process.poll() is not None:
            notice = "GPU telemetry unavailable (monitor exited; values may be stale)"
        elif updated is None:
            notice = "GPU telemetry loading…"
        elif time.monotonic() - updated > max(10, self.interval * 3):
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


def clean(value):
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", str(value))


def duration(started, now):
    if started is None:
        return "—"
    seconds = max(0, int(now - started))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def task_label(task):
    try:
        name = json_config(task).get("name") or task["script"]
    except (ValueError, TypeError, AttributeError):
        name = task["script"]
    return clean(f"{task['id'][:8]} {name}")


def json_config(task):
    import json

    return json.loads(task["config"])


def render(tasks, gpus, cpu, now=None):
    now = time.time() if now is None else now
    counts = Counter(task["status"] for task in tasks)
    lines = [
        f"Task queue · {socket.gethostname()} · {datetime.fromtimestamp(now):%H:%M:%S}",
        f"Host CPU: {cpu} · GPU% = GPU compute utilization",
        "",
        "  Task group     Count",
    ]
    for status in ("running", "queued", "succeeded", "failed"):
        lines.append(f"  {status.capitalize():<14} {counts[status]:>5}")
    queued = [task for task in tasks if task["status"] == "queued"]
    lines += [
        "  Next  "
        + (
            " < ".join(
                task_label(t) + " @" + (t.get("github_user") or "?") for t in queued[:3]
            )
            or "none queued"
        ),
        "",
        "GPU activity",
        f"{'GPU':<4} {'GPU%':>5} {'Memory MiB':>17} "
        f"{'Running':>10} {'GitHub':<16} Task",
    ]
    for gpu in gpus:
        assigned = [
            task
            for task in tasks
            if task["status"] == "running"
            and task.get("host") == socket.gethostname()
            and task.get("gpu") in (gpu["index"], gpu["uuid"])
        ]
        task = assigned[0] if assigned else None
        runtime = duration(task.get("started"), now) if task else "—"
        user = clean(task.get("github_user") or "unknown") if task else "—"
        label = task_label(task) if task else "— (no queue task)"
        lines.append(
            f"{gpu['index']:<4} {gpu['compute']:>5} "
            f"{gpu['used'] + ' / ' + gpu['total']:>17} {runtime:>10} {user:<16} {label}"
        )
    if not gpus:
        lines.append("GPU telemetry unavailable")
    failures = sorted(
        (t for t in tasks if t["status"] == "failed"),
        key=lambda t: t.get("finished") or 0,
        reverse=True,
    )[:3]
    if failures:
        lines += ["", "Recent failures"]
        for task in failures:
            lines.append(
                f"  {task_label(task)} @{clean(task.get('github_user') or 'unknown')} "
                f"exit={task.get('returncode')} · "
                f"{clean(task.get('error') or 'see stderr.log')[:180]}"
            )
            lines.append(f"    logs: {clean(task.get('output_dir') or 'unavailable')}")
    return "\n".join(lines)


def clip_cells(text, limit):
    """Clip visible terminal cells, including wide Unicode task names."""
    output, width = [], 0
    for char in text:
        cells = (
            0
            if unicodedata.combining(char)
            else 2
            if unicodedata.east_asian_width(char) in ("W", "F")
            else 1
        )
        if width + cells > limit:
            break
        output.append(char)
        width += cells
    return "".join(output)


def frame(text, styled=False, size=None):
    """Apply the spend dashboard palette after clipping visible text."""
    size = size or shutil.get_terminal_size((120, 40))
    width = max(1, size.columns - 1)
    lines = []
    for line in text.splitlines():
        line = clean(re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line))
        label = line.strip()
        codes = ""
        if label.startswith("Task queue ·"):
            codes = "1;36"
        elif label in ("GPU activity", "Recent failures"):
            line += " " + "─" * max(0, width - len(line) - 1)
            codes = "1;36" if label == "GPU activity" else "1;91"
        elif any(word in label.lower() for word in ("unavailable", "unknown", "stale")):
            codes = "33"
        elif label.startswith(("Host CPU:", "Task group", "GPU ", "logs:")):
            codes = "90"
        elif match := re.fullmatch(r"(Running|Queued|Succeeded|Failed)\s+(\d+)", label):
            codes = (
                {
                    "Running": "1;32",
                    "Queued": "36",
                    "Succeeded": "32",
                    "Failed": "1;91",
                }[match[1]]
                if int(match[2])
                else "90"
            )
        elif label.startswith("Next "):
            codes = "90" if "none queued" in label else "36"
        elif re.match(r"^\d+\s", label):
            if "no queue task" in label:
                # Unassigned GPU activity may belong to an external process.
                metrics = label.split()
                codes = "90" if metrics[1:3] == ["0", "0"] else "33"
            else:
                codes = "32"
        elif "exit=" in label:
            codes = "91"
        line = clip_cells(line, width)
        if styled and codes:
            line = f"\033[{codes}m{line}\033[0m"
        lines.append(line)
    if len(lines) > size.lines:
        lines = lines[: max(0, size.lines - 1)] + [
            clip_cells("… enlarge terminal to see all rows", width)
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a finite positive number")
    terminal = sys.stdout.isatty() and not args.once
    styled = sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ
    previous = None
    telemetry = None
    try:
        if terminal:
            print("\033[?1049h\033[?25lLoading queue…", end="", flush=True)
            try:
                telemetry = LiveGPUs(args.interval)
            except OSError:
                pass
        while True:
            started = time.monotonic()
            warnings = []
            try:
                tasks = read_tasks(args.db)
            except sqlite3.Error:
                tasks = None
                warnings.append(
                    f"Queue unavailable: {args.db} (missing, unreadable, or locked)"
                )
            gpu_notice = ""
            if terminal:
                gpus, gpu_notice = (
                    telemetry.snapshot()
                    if telemetry
                    else ([], "GPU telemetry unavailable")
                )
            else:
                try:
                    gpus = gpu_rows()
                except (OSError, ValueError, subprocess.SubprocessError):
                    gpus = []
            cpu = "sampling…"
            try:
                current = cpu_sample()
                if previous is None:
                    time.sleep(0.1)
                    previous, current = current, cpu_sample()
                cpu = f"{cpu_percent(previous, current):.1f}%"
                previous = current
            except (OSError, ValueError, IndexError):
                cpu = "unavailable"
            if tasks is None:
                output = "\n".join(warnings) + "\n" + render([], gpus, cpu)
                output = output.replace("Count", "Count (unknown)")
                # Do not represent a failed read as an empty queue.
                output = re.sub(
                    r"(Running|Queued|Succeeded|Failed)(\s+)0", r"\1\2?", output
                )
                output = output.replace("none queued", "unknown").replace(
                    "no queue task", "assignment unknown"
                )
            else:
                output = render(tasks, gpus, cpu)
            if gpu_notice:
                if not gpus:
                    output = output.replace("GPU telemetry unavailable", gpu_notice)
                else:
                    output += "\n" + gpu_notice
            if sys.stdout.isatty():
                output = frame(output, styled=styled)
            print(("\033[H\033[J" if terminal else "") + output, flush=True)
            if args.once or not terminal:
                return 1 if tasks is None else 0
            time.sleep(max(0, args.interval - (time.monotonic() - started)))
    except KeyboardInterrupt:
        return 0
    finally:
        if terminal:
            print("\033[?25h\033[?1049l", end="", flush=True)
        if telemetry:
            telemetry.close()


if __name__ == "__main__":
    sys.exit(main())
