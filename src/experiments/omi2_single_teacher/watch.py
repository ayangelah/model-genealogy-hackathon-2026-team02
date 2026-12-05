# ruff: noqa: E501
"""Laptop-only bounded recovery, report updates, and final publication."""

import json
import subprocess
import sys
import time

from common import ARTIFACTS, REPO, SOURCE, atomic
from laptop import sync


def publish():
    files = [
        "WRITEUP.md",
        "in_progress.html",
        "final_report.html",
        "methods.html",
        "results/frozen.json",
        "results/evaluation.json",
    ]
    if (SOURCE / "report_text_edits.json").exists():
        files.append("report_text_edits.json")
    paths = [str((SOURCE / f).relative_to(REPO)) for f in files]

    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )

    git("add", *paths)
    if subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", *paths], cwd=REPO
    ).returncode:
        git(
            "commit",
            "--only",
            "-m",
            "Report old OMI-2 matched-base teacher attribution",
            "--",
            *paths,
        )
    for _ in range(3):
        git("fetch", "origin", "main")
        git("merge", "--no-edit", "origin/main")
        push = subprocess.run(
            ["git", "push", "origin", "main"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if push.returncode:
            continue
        git("fetch", "origin", "main")
        if (
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"], cwd=REPO
            ).returncode
            == 0
        ):
            atomic(
                ARTIFACTS / "publication.json",
                dict(published=True, commit=git("rev-parse", "HEAD").stdout.strip()),
            )
            return
    raise RuntimeError(
        "Publication needs reconciliation; scientific artifacts preserved"
    )


def main():
    deadline = time.monotonic() + 72 * 3600
    failures = 0
    while time.monotonic() < deadline:
        try:
            sync()
            state = json.loads((ARTIFACTS / "status.json").read_text())
            tasks = state["tasks"]
            superseded = {t.get("supersedes_task_id") for t in tasks}
            tasks = [t for t in tasks if t["id"] not in superseded]
            subprocess.run(
                [sys.executable, str(SOURCE / "render_report.py")],
                check=True,
                timeout=60,
            )
            failed = [t for t in tasks if t["status"] in ("failed", "cancelled")]
            if failed:
                atomic(
                    ARTIFACTS / "watch_state.json",
                    dict(
                        phase="held after task failure",
                        task_ids=[t["id"] for t in failed],
                        automatic_retry=False,
                    ),
                )
                return
            training = [t for t in tasks if t["stage"] == "train"]
            if len(training) == 8 and all(t["status"] == "succeeded" for t in training):
                subprocess.run(
                    [sys.executable, str(SOURCE / "analyze.py")],
                    check=True,
                    timeout=180,
                )
                subprocess.run(
                    [sys.executable, str(SOURCE / "render_report.py")],
                    check=True,
                    timeout=60,
                )
                result = json.loads((SOURCE / "results/evaluation.json").read_text())
                text = "\n## Completed results\n\n| Student | Math teacher | NNLS teacher | Held-out relative residual |\n| --- | --- | --- | ---: |\n"
                for student, r in result["public"].items():
                    text += f"| {student.split('/')[-1][:8]} | {', '.join(r['math_teachers']) or 'None'} | {r['nnls_top'] or 'None'} | {r['test_relative_residual']:.4f} |\n"
                text += "\nReports: final_report.html; methods.html. Curated results and task provenance: results/evaluation.json. Raw scores and resumable adapters remain in authoritative queue task outputs.\n"
                path = SOURCE / "WRITEUP.md"
                if "## Completed results" not in path.read_text():
                    path.write_text(path.read_text() + text)
                publish()
                atomic(
                    ARTIFACTS / "watch_state.json", dict(phase="complete and published")
                )
                return
            failures = 0
            atomic(
                ARTIFACTS / "watch_state.json",
                dict(phase="monitoring", updated=time.time()),
            )
        except Exception as exc:
            failures += 1
            atomic(
                ARTIFACTS / "watch_error.json",
                dict(
                    error=type(exc).__name__,
                    detail=str(exc),
                    consecutive_failures=failures,
                ),
            )
            if failures >= 3:
                raise
        time.sleep(30)
    raise TimeoutError("Watcher exceeded 72 hours")


if __name__ == "__main__":
    main()
