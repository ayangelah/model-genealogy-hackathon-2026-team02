"""Laptop-only attribution tables and matrices, preserving user report edits."""

import argparse
import html
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows.analysis import DATASETS, TEACHERS

sys.path.insert(0, "/Users/clayjones/code/research-infra/graphing-utils")
g = importlib.import_module("research_graphing")
document = importlib.import_module("research_graphing.document").report_document
check_report = importlib.import_module("research_graphing.validation").check_report
SOURCE = Path(__file__).resolve().parent


def table(headers, rows):
    def row(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<table><thead>"
        + row(headers, "th")
        + "</thead><tbody>"
        + "".join(row(r, "td") for r in rows)
        + "</tbody></table>"
    )


def render(results, output=None):
    labels = json.loads(
        (SOURCE.parent / "reference_nll/results_corrected9/evaluation.json").read_text()
    )["students"]
    sections = []
    charts = []
    for ds, r in results.items():
        data = []
        for student, methods in r["students"].items():
            truth = (
                labels.get(student, labels.get("henryac/" + student, {}))
                .get("answer_key_teachers", {})
                .get(DATASETS[ds], [])
            )
            for method, v in methods.items():
                weights = (
                    ", ".join(
                        f"{t} {w:.3f}"
                        for t, w in sorted(v["weights"].items(), key=lambda x: -x[1])
                        if w > 1e-8
                    )
                    or "none"
                )
                data.append(
                    [
                        student[:8],
                        method,
                        ", ".join(truth) or "none",
                        v["predicted"] or "none",
                        weights,
                        f"{v['test_rmse']:.4f}",
                    ]
                )
        sections.append(
            g.toggle_section(
                ds.upper(),
                table(
                    [
                        "Student",
                        "Method",
                        "Actual teachers",
                        "Top prediction",
                        "Weights",
                        "Test RMSE",
                    ],
                    data,
                ),
                section_id="results-" + ds,
            )
        )
        for split in ["calibration", "test"]:
            charts.append(
                g.chart_html(
                    ds + "-" + split,
                    ds.upper() + " " + split,
                    [
                        dict(
                            type="heatmap",
                            x=TEACHERS,
                            y=TEACHERS,
                            z=r[split + "_matrix"],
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
    content = g.toggle_section(
        "Influence matrices", g.chart_grid(charts), section_id="influence-matrices"
    ) + "".join(sections)
    script = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    path = Path(output) if output else SOURCE / "reports/attribution.html"
    path.parent.mkdir(exist_ok=True)
    title = (
        "Category attribution"
        if len(results) == 4
        else "Category attribution — partial"
    )
    g.write_report(path, document(title, script + content))
    parser = importlib.import_module("research_graphing.validation").Charts()
    parser.feed(path.read_text())
    issues = parser.errors + check_report(path.parent)
    if issues:
        raise RuntimeError(str(issues))
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    print(render(json.loads(args.results.read_text())))


if __name__ == "__main__":
    main()
