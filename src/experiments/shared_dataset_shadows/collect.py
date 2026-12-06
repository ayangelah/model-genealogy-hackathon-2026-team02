# ruff: noqa: E402, E501
"""Laptop-only matched-baseline comparison, reports, and automatic collection."""

import argparse
import base64
import fcntl
import gzip
import importlib
import json
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(SOURCE.parent / "omi2_single_teacher"))
remote = importlib.import_module("laptop").remote
from experiments.category_shadows.analysis import (
    DATASETS as CATEGORIES,
)
from experiments.category_shadows.analysis import (
    PUBLIC,
    TEACHERS,
    evaluate,
)
from experiments.category_shadows.report import document, g, table
from experiments.omi2_single_teacher.common import atomic
from experiments.shared_dataset_shadows.common import DATASETS, ROOT

ARTIFACTS = REPO / "outputs/shared_dataset_shadows"
FETCH = """import json,sys,gzip,base64
from pathlib import Path
import sqlite3
root=Path(json.load(sys.stdin)['root'])
data={name:json.loads((root/(name+'.json')).read_text()) for name in ['status','bundle','provenance']}
with sqlite3.connect('file:/home/team02/model-genealogy/task_queue.sqlite3?mode=ro',uri=True) as db:
 db.row_factory=sqlite3.Row
 training=[]
 for task in db.execute('select id,status,config from tasks'):
  cfg=json.loads(task['config'])
  if (cfg.get('experiment_root')==str(root) or cfg.get('parent_experiment_root')==str(root)) and cfg.get('stage')=='train':
   training.append(dict(id=task['id'],status=task['status'],dataset=cfg['dataset'],teacher=cfg['teacher'],training_examples=cfg.get('training_examples',80),supersedes_task_id=cfg.get('supersedes_task_id'),prompt_ids=cfg['splits']['train']))
 data['training']=training
print(json.dumps(dict(data=base64.b64encode(gzip.compress(json.dumps(data).encode())).decode())))"""


def compare(results, baseline, labels):
    records = []
    totals = {
        m: dict(old=0, new=0, n=0, null_correct=0, null_n=0)
        for m in ["sparse", "nnls", "nearest"]
    }
    for ds, result in results.items():
        for student in PUBLIC:
            truth = labels["henryac/" + student]["answer_key_teachers"].get(
                CATEGORIES[ds], []
            )
            for method, entry in result["students"][student].items():
                old = baseline[ds]["students"][student][method]
                new_correct = (
                    entry["predicted"] in truth if truth else entry["predicted"] is None
                )
                old_correct = (
                    old["predicted"] in truth if truth else old["predicted"] is None
                )
                row = dict(
                    dataset=ds,
                    training_dataset=next(k for k, v in DATASETS.items() if v == ds),
                    student=student,
                    method=method,
                    truth=truth,
                    old_predicted=old["predicted"],
                    new_predicted=entry["predicted"],
                    old_correct=old_correct,
                    new_correct=new_correct,
                    old_test_rmse=old["test_rmse"],
                    new_test_rmse=entry["test_rmse"],
                    weights=entry["weights"],
                )
                records.append(row)
                if truth:
                    totals[method]["old"] += int(old_correct)
                    totals[method]["new"] += int(new_correct)
                    totals[method]["n"] += 1
                else:
                    totals[method]["null_correct"] += int(new_correct)
                    totals[method]["null_n"] += 1
    return dict(totals=totals, records=records, complete=len(results) == 4)


def render(results, baseline, comparison):
    sections = []
    totals = comparison["totals"]
    summary = table(
        ["Method", "Old correct", "New correct", "Null correct"],
        [
            [
                m,
                f"{v['old']}/{v['n']}",
                f"{v['new']}/{v['n']}",
                f"{v['null_correct']}/{v['null_n']}",
            ]
            for m, v in totals.items()
        ],
    )
    sections.append(
        g.toggle_section(
            "Matched accuracy",
            summary,
            section_id="matched-accuracy",
            description="Same Gemma-12B public students and held-out responses. Muse uses fewer unique examples.",
        )
    )
    data = []
    for r in comparison["records"]:
        if r["method"] != "sparse" or not r["truth"]:
            continue
        weights = ", ".join(
            f"{t} {w:.3f}"
            for t, w in sorted(r["weights"].items(), key=lambda x: -x[1])
            if w > 1e-6
        )
        data.append(
            [
                r["training_dataset"],
                r["student"][:8],
                ", ".join(r["truth"]),
                r["old_predicted"],
                r["new_predicted"],
                weights,
                f"{r['old_test_rmse']:.4f}",
                f"{r['new_test_rmse']:.4f}",
            ]
        )
    sections.append(
        g.toggle_section(
            "Sparse fit",
            table(
                [
                    "New training data",
                    "Student",
                    "Actual",
                    "Old top",
                    "New top",
                    "New weights",
                    "Old test RMSE",
                    "New test RMSE",
                ],
                data,
            ),
            section_id="sparse-results",
        )
    )
    charts = []
    recovery = []
    for ds, r in results.items():
        for label, result in [("Old", baseline[ds]), ("New", r)]:
            charts.append(
                g.chart_html(
                    ds + "-" + label,
                    label + " " + CATEGORIES[ds],
                    [
                        dict(
                            type="heatmap",
                            x=TEACHERS,
                            y=TEACHERS,
                            z=result["calibration_matrix"],
                            colorscale="RdBu",
                            reversescale=True,
                            zmid=0,
                        )
                    ],
                    x_label="Shadow teacher",
                    y_label="Probe teacher",
                    y_scale="category",
                    show_legend=False,
                )
            )
            recovery.append(
                [
                    CATEGORIES[ds],
                    label,
                    *[
                        sum(result["pure_recovery"][m][t] == t for t in TEACHERS)
                        for m in ["sparse", "nnls", "nearest"]
                    ],
                ]
            )
    sections.append(
        g.toggle_section(
            "Influence matrices", g.chart_grid(charts), section_id="matrices"
        )
    )
    sections.append(
        g.toggle_section(
            "Held-out shadow recovery",
            table(
                ["Category", "Training data", "Sparse /8", "NNLS /8", "Nearest /8"],
                recovery,
            ),
            section_id="pure-recovery",
        )
    )
    script = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    title = "Shared-dataset Gemma shadows" + (
        "" if comparison["complete"] else " — partial"
    )
    path = SOURCE / (
        "final_report.html" if comparison["complete"] else "in_progress.html"
    )
    g.write_report(
        path, document(title, script + "<h1>" + title + "</h1>" + "".join(sections))
    )
    errors = importlib.import_module("research_graphing.validation").check_report(
        SOURCE
    )
    if errors:
        raise RuntimeError(str(errors))
    return str(path)


def run(watch=False):
    ARTIFACTS.mkdir(exist_ok=True, parents=True)
    baseline = json.loads(
        (SOURCE.parent / "category_shadows/results/attribution.json").read_text()
    )
    labels = json.loads(
        (SOURCE.parent / "reference_nll/results_corrected9/evaluation.json").read_text()
    )["students"]
    deadline = time.monotonic() + 24 * 3600
    previous = None
    with (ARTIFACTS / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            response = remote(FETCH, dict(root=str(ROOT)), timeout=90)
            data = json.loads(gzip.decompress(base64.b64decode(response["data"])))
            atomic(ARTIFACTS / "evaluation_status.json", data["status"])
            signature = json.dumps(data["bundle"], sort_keys=True)
            if data["bundle"]["datasets"] and signature != previous:
                results = evaluate(data["bundle"])
                comparison = compare(results, baseline, labels)
                atomic(ARTIFACTS / "bundle.json", data["bundle"])
                atomic(ARTIFACTS / "attribution.json", results)
                atomic(ARTIFACTS / "comparison.json", comparison)
                atomic(
                    ARTIFACTS / "provenance.json",
                    dict(datasets=data["provenance"], training=data["training"]),
                )
                path = render(results, baseline, comparison)
                print(
                    json.dumps(
                        dict(
                            complete=comparison["complete"],
                            totals=comparison["totals"],
                            report=path,
                        )
                    ),
                    flush=True,
                )
                previous = signature
            if not watch or data["status"]["complete"]:
                return
            if time.monotonic() > deadline:
                raise TimeoutError("Collector exceeded 24 hours")
            time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    run(parser.parse_args().watch)
