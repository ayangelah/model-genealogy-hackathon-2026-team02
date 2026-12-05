"""Read-only terminal view of the SQLite queue and local NVIDIA GPUs."""

import argparse
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path


def read_snapshot(database):
    """Return displayed rows, exact global counts, and telemetry in one snapshot."""
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        # Keep all panels consistent without loading archived configs/tracebacks.
        counts = dict(db.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status"))
        tasks = []
        for query, params in (
            (
                "SELECT * FROM tasks WHERE status = 'running' AND host = ?",
                (socket.gethostname(),),
            ),
            (
                "SELECT * FROM tasks WHERE status = 'queued' "
                "ORDER BY created, id LIMIT 3",
                (),
            ),
            (
                "SELECT * FROM tasks WHERE status = 'failed' "
                "ORDER BY finished DESC, id DESC LIMIT 3",
                (),
            ),
        ):
            tasks.extend(dict(row) for row in db.execute(query, params))
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='host_telemetry'"
        ).fetchone()
        row = (
            db.execute(
                "SELECT payload FROM host_telemetry WHERE host=?",
                (socket.gethostname(),),
            ).fetchone()
            if exists
            else None
        )
        return tasks, counts, json.loads(row[0]) if row else None


def read_tasks(database):
    """Return only the running/queued/failed rows needed by the dashboard."""
    return read_snapshot(database)[0]


def cached_telemetry(value, now=None):
    if value is None:
        return [], "unavailable", "Controller telemetry unavailable (update controller)"
    now = time.time() if now is None else now
    age = max(0, now - value["updated"])
    notice = value.get("notice", "")
    if value.get("state") != "running" or age > 10:
        notice = f"Controller telemetry stale · {age:.0f}s old · {value.get('state')}"
    elif value.get("gpu_updated") and now - value["gpu_updated"] > 10:
        notice = "GPU telemetry stale (controller is still running)"
    cpu = value.get("cpu", "unavailable")
    if age > 10 or value.get("state") != "running":
        cpu += " (stale)"
    return value.get("gpus", []), cpu, notice


def host_ram():
    """Read system RAM on the watched host; reclaimable cache is available RAM."""
    try:
        fields = dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        total = int(fields["MemTotal"].split()[0])
        available = int(fields["MemAvailable"].split()[0])
        if not 0 <= available <= total or total <= 0:
            return "unavailable"
        used = total - available
        return f"{100 * used / total:.1f}% ({used / 2**20:.0f}/{total / 2**20:.0f} GiB)"
    except (OSError, ValueError, KeyError, IndexError):
        return "unavailable"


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


def format_percent(value):
    try:
        value = float(value)
        if math.isfinite(value) and 0 <= value <= 100:
            return "0%" if value == 0 else f"{value:.1f}%"
    except (TypeError, ValueError):
        pass
    return "N/A"


def resource_color(value):
    """Low (<10%), partial (10–90%), and near-full (>=90%) utilization."""
    if "stale" in value:
        return "1;93"
    match = re.search(r"(\d+(?:\.\d+)?)%", value)
    if not match:
        return "90"
    percent = float(match[1])
    return "1;92" if percent < 10 else "1;93" if percent < 90 else "1;91"


def render(tasks, gpus, cpu, now=None, counts=None, ram="unavailable"):
    now = time.time() if now is None else now
    counts = (
        Counter(counts)
        if counts is not None
        else Counter(task["status"] for task in tasks)
    )
    lines = [
        f"Task queue · {socket.gethostname()} · {datetime.fromtimestamp(now):%H:%M:%S}",
        f"Host CPU: {cpu} · RAM: {ram}",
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
        f"{'GPU':<4} {'GPU%':>6} {'VRAM%':>6} {'Running':>10} {'GitHub':<16} Task",
    ]
    for gpu in gpus:
        assigned = [
            task
            for task in tasks
            if task["status"] == "running"
            and task.get("host") == socket.gethostname()
            and any(
                device in (gpu["index"], gpu["uuid"])
                for device in (task.get("gpu") or "").split(",")
            )
        ]
        task = assigned[0] if assigned else None
        runtime = duration(task.get("started"), now) if task else "—"
        user = clean(task.get("github_user") or "unknown") if task else "—"
        label = task_label(task) if task else "— (no queue task)"
        memory = "N/A"
        try:
            used, total = float(gpu["used"]), float(gpu["total"])
            if (
                math.isfinite(used)
                and math.isfinite(total)
                and 0 <= used <= total
                and total > 0
            ):
                memory = format_percent(100 * used / total)
        except (TypeError, ValueError):
            pass
        lines.append(
            f"{gpu['index']:<4} {format_percent(gpu['compute']):>6} "
            f"{memory:>6} {runtime:>10} {user:<16} {label}"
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
            codes = "90"
        elif label in ("GPU activity", "Recent failures"):
            line += " " + "─" * max(0, width - len(line) - 1)
            codes = "1;36" if label == "GPU activity" else "1;91"
        elif any(word in label.lower() for word in ("unavailable", "unknown", "stale")):
            codes = "33"
        elif label.startswith("Host CPU:"):
            codes = "1;96"
        elif label.startswith(("Task group", "GPU ", "logs:")):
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
                codes = "90" if metrics[1:3] == ["0%", "0%"] else "33"
            else:
                codes = "32"
        elif "exit=" in label:
            codes = "91"
        line = clip_cells(line, width)
        if styled and codes:
            # Color each resource independently, after clipping plain text so
            # ANSI escape sequences never consume terminal columns.
            def highlight(value):
                return f"\033[{resource_color(value)}m{value}\033[0;{codes}m"

            if label.startswith("Host CPU:"):
                line = re.sub(
                    r"(?:Host CPU: |RAM: )[^·]+",
                    lambda match: highlight(match[0]),
                    line,
                )
            elif re.match(r"^\d+\s", label):
                line = re.sub(
                    r"^(\d+\s+)(\S+)(\s+)(\S+)",
                    lambda match: (
                        match[1] + highlight(match[2]) + match[3] + highlight(match[4])
                    ),
                    line,
                    count=1,
                )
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
    try:
        if terminal:
            print("\033[?1049h\033[?25lLoading queue…", end="", flush=True)
        while True:
            started = time.monotonic()
            warnings = []
            try:
                tasks, counts, telemetry = read_snapshot(args.db)
            except (sqlite3.Error, ValueError):
                tasks, telemetry = None, None
                warnings.append(
                    f"Queue unavailable: {args.db} (missing, unreadable, or locked)"
                )
            gpus, cpu, gpu_notice = cached_telemetry(telemetry)
            ram = host_ram()
            if tasks is None:
                output = "\n".join(warnings) + "\n" + render([], gpus, cpu, ram=ram)
                output = output.replace("Count", "Count (unknown)")
                # Do not represent a failed read as an empty queue.
                output = re.sub(
                    r"(Running|Queued|Succeeded|Failed)(\s+)0", r"\1\2?", output
                )
                output = output.replace("none queued", "unknown").replace(
                    "no queue task", "assignment unknown"
                )
            else:
                output = render(tasks, gpus, cpu, counts=counts, ram=ram)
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


if __name__ == "__main__":
    sys.exit(main())
