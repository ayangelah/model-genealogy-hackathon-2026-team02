"""Publish completed small results and laptop-rendered reports on main."""

import json
import subprocess

from common import SOURCE, atomic, digest


def main():
    repo = SOURCE.parents[2]
    artifacts = repo / "outputs/dataset_reference_nll"
    recovered = artifacts / "recovered"
    if not (recovered / "complete.json").exists():
        raise RuntimeError("Scientific results are incomplete")
    complete = json.loads((recovered / "complete.json").read_text())
    raw = (recovered / "results/rankings.frozen.json").read_bytes()
    if digest(raw) != complete["rankings_sha256"]:
        raise ValueError("Frozen result digest mismatch")
    destination = SOURCE / "results"
    destination.mkdir(exist_ok=True)
    paths = []
    for name in ("rankings.frozen.json", "freeze_receipt.json", "evaluation.json"):
        path = destination / name
        path.write_bytes((recovered / "results" / name).read_bytes())
        paths.append(path)
    receipt = json.loads((recovered / "launch_receipt.json").read_text())
    atomic(destination / "launch_receipt.json", receipt)
    paths.append(destination / "launch_receipt.json")
    for name in ("streaming_launch_receipt.json", "streaming_handoff.json"):
        source = recovered / name
        if source.exists():
            atomic(destination / name, json.loads(source.read_text()))
            paths.append(destination / name)
    evaluation = json.loads((destination / "evaluation.json").read_text())
    note = SOURCE / "WRITEUP.md"
    text = note.read_text().split("\n## Completed results\n")[0]
    text += (
        "\n## Completed results\n\n| Dataset | "
        "Category top-1 hits / positive students | Mean teacher AUROC |\n"
        "| --- | ---: | ---: |\n"
    )
    for dataset, row in evaluation["summary"].items():
        auc = row["mean_category_auroc"]
        text += (
            (
                f"| {dataset} | {row['unique_top_category_hits']} / "
                f"{row['category_positive_students']} | {auc:.4f} |\n"
            )
            if auc is not None
            else f"| {dataset} | N/A | N/A |\n"
        )
    text += (
        "\nGeneration execution commit: "
        + receipt["commit"]
        + ". Ranking SHA256: "
        + complete["rankings_sha256"]
        + ".\n"
    )
    streaming = recovered / "streaming_launch_receipt.json"
    if streaming.exists():
        text += (
            "\nStreaming scoring commit: "
            + json.loads(streaming.read_text())["commit"]
            + ".\n"
        )
    note.write_text(text)
    paths += [
        note,
        SOURCE / "in_progress.html",
        SOURCE / "final_report.html",
        SOURCE / "methods.html",
    ]

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("branch", "--show-current") != "main":
        raise RuntimeError("Main checkout required for result publication")
    git("add", "-f", *[str(p.relative_to(repo)) for p in paths])
    if git("diff", "--cached", "--name-only", "--", str(SOURCE.relative_to(repo))):
        # Path-specific commit preserves any unrelated staged work.
        git(
            "commit",
            "-m",
            "Publish eight-dataset teacher attribution results",
            "--",
            *[str(p.relative_to(repo)) for p in paths],
        )
    for _ in range(3):
        git("fetch", "origin", "main")
        git("merge", "--no-edit", "origin/main")
        try:
            git("push", "origin", "HEAD:main")
        except subprocess.CalledProcessError:
            continue
        git("fetch", "origin", "main")
        git("merge-base", "--is-ancestor", "origin/main", "HEAD")
        atomic(
            artifacts / "publication.json",
            dict(commit=git("rev-parse", "HEAD"), status="published"),
        )
        return
    raise RuntimeError("Publication remains pending after concurrent updates")


if __name__ == "__main__":
    main()
