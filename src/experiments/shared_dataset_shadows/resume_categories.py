"""Resume completed category shadows with disjoint, same-dataset evaluation."""

import argparse
import fcntl
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import TEACHERS
from experiments.omi2_single_teacher.common import atomic, digest, rows
from experiments.shared_dataset_shadows.common import REPO, ROOT, SHARED, freeze
from experiments.shared_dataset_shadows.correct_math import cycle, select_heldout
from genealogy.task_queue import Queue

CATEGORIES = {"folio": "reasoning", "ifbench": "IF", "when2call": "agentic"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=CATEGORIES, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    ds = args.dataset
    root = ROOT / (ds + "-same-dataset-v2")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = Queue(REPO / "task_queue.sqlite3")
        trained = {}
        with q.connect() as db:
            for row in db.execute("select * from tasks where status='succeeded'"):
                t = dict(row)
                c = json.loads(t["config"])
                if (
                    (
                        c.get("experiment_root") == str(ROOT)
                        or c.get("parent_experiment_root") == str(ROOT)
                    )
                    and c.get("dataset") == ds
                    and c.get("stage") == "train"
                ):
                    assert c["teacher"] not in trained
                    result = json.loads(
                        (Path(t["output_dir"]) / "result.json").read_text()
                    )
                    assert result["steps"] == 15 and result["dataset"] == ds
                    t["job"] = c
                    trained[c["teacher"]] = t
        assert set(trained) == set(TEACHERS)
        train_rows = []
        for t in trained.values():
            c = t["job"]
            assert digest(Path(c["responses"]).read_bytes()) == c["response_sha256"]
            train_rows.extend(rows(c["responses"]))
        probes = select_heldout(rows(SHARED / "prompts" / (ds + ".jsonl")), train_rows)
        sha = freeze(root / "probes" / (ds + ".jsonl"), probes)
        atomic(
            root / "probes/manifest.json",
            [dict(dataset=ds, category=CATEGORIES[ds], prompts=40, sha256=sha)],
        )
        split = dict(
            calibration=[p["prompt_id"] for p in probes[:20]],
            test=[p["prompt_id"] for p in probes[20:]],
        )
        atomic(root / "splits.json", split)
        atomic(
            root / "training_provenance.json",
            {
                teacher: dict(
                    task_id=t["id"],
                    commit=t["commit_sha"],
                    training_examples=len(rows(t["job"]["responses"])),
                )
                for teacher, t in trained.items()
            },
        )
        available = {
            (r["teacher"], r["prompt_id"]): r for r in rows(SHARED / (ds + ".jsonl"))
        }
        reused = [
            available[t, p["prompt_id"]]
            for p in probes
            for t in TEACHERS
            if (t, p["prompt_id"]) in available
        ]
        if not (root / "generation/responses.jsonl").exists():
            freeze(root / "generation/responses.jsonl", reused)
            freeze(root / "generation" / (ds + ".jsonl"), reused)
        atomic(
            root / "status.json",
            dict(
                complete=False,
                stage="heldout_generation",
                reused=len(reused),
                expected=320,
                dataset=ds,
            ),
        )
        sys.path.insert(
            0, str(Path(__file__).resolve().parents[1] / "dataset_reference_nll")
        )
        generator = importlib.import_module("generate")
        if not generator.generate(
            root, workers=64, datasets={ds: CATEGORIES[ds]}, limit=40, balanced=True
        ):
            raise RuntimeError(
                "Generation incomplete; inspect durable receipts before retry"
            )
        with q.connect() as db:
            row = db.execute(
                "select priority from experiment_priorities where experiment_root=?",
                (str(ROOT / ds / "scoring"),),
            ).fetchone()
        q.set_experiment_priority(
            str(root),
            row[0] if row else 12,
            "User resumed other categories; prioritize ready scoring",
        )
        deadline = time.monotonic() + 6 * 3600
        while not cycle(
            q,
            root,
            trained,
            args.commit,
            split,
            dataset=ds,
            name_prefix="sameeval-" + ds,
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("Category scoring exceeded six hours")
            time.sleep(20)


if __name__ == "__main__":
    main()
