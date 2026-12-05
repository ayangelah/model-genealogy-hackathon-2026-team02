"""Read-only terminal view of the SQLite queue and local NVIDIA GPUs."""

import argparse
import csv
import io
import math
import re
import socket
import sqlite3
import subprocess
import sys
import time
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


def gpu_rows():
    output = command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a finite positive number")
    terminal = sys.stdout.isatty() and not args.once
    previous = None
    try:
        if terminal:
            print("\033[?1049h\033[?25lLoading queue…", end="", flush=True)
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
            print(("\033[H\033[2J" if terminal else "") + output, flush=True)
            if args.once or not terminal:
                return 1 if tasks is None else 0
            time.sleep(max(0, args.interval - (time.monotonic() - started)))
    except KeyboardInterrupt:
        return 0
    finally:
        if terminal:
            print("\033[?25h\033[?1049l", end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
