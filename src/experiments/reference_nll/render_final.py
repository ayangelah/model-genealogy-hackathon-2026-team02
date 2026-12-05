"""Render frozen eight-student rankings after the separately recorded label check."""

import html
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/clayjones/code/research-infra/graphing-utils")
g = importlib.import_module("research_graphing")
document = importlib.import_module("research_graphing.document").report_document
check_report = importlib.import_module("research_graphing.validation").check_report
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[2] / "outputs/reference_nll/recovered/results"
COLORS = dict(
    zip(
        ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"],
        [
            "#2563eb",
            "#ea580c",
            "#16a34a",
            "#9333ea",
            "#dc2626",
            "#0891b2",
            "#a16207",
            "#db2777",
        ],
    )
)


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + html.escape(str(v)) + "</th>" for v in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


def main():
    frozen = json.loads((DATA / "rankings.frozen.json").read_text())
    evaluation = json.loads((DATA / "evaluation.json").read_text())
    rankings = frozen["rankings"]
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    summary = []
    charts = []
    tables = []
    for student, rows in rankings.items():
        top = [
            r["teacher"] for r in rows if r["mean_nll_drop"] == rows[0]["mean_nll_drop"]
        ]
        check = evaluation["students"][student]
        summary.append(
            [
                student.split("/")[-1][:8],
                ", ".join(top),
                check["any_teacher_match"],
                check["math_teacher_match"],
            ]
        )
        traces = [
            {
                "type": "bar",
                "name": r["teacher"],
                "x": [r["teacher"]],
                "y": [r["mean_nll_drop"]],
                "marker": {"color": COLORS[r["teacher"]]},
            }
            for r in rows
        ]
        charts.append(
            g.chart_html(
                "ranking-" + student.split("/")[-1],
                student.split("/")[-1][:8],
                traces,
                x_label="Teacher (ranked)",
                y_label="Mean NLL drop (nats/token)",
                caption=f"{rows[0]['n']} paired prompts per teacher",
            )
        )
        tables.append(
            g.toggle_section(
                student.split("/")[-1],
                table(
                    ["Rank", "Teacher", "Mean NLL drop", "Prompts"],
                    [
                        [i + 1, r["teacher"], f"{r['mean_nll_drop']:.6f}", r["n"]]
                        for i, r in enumerate(rows)
                    ],
                ),
                section_id="table-" + student.split("/")[-1],
            )
        )
    body += g.toggle_section(
        "Top teacher versus answer key",
        table(
            ["Student", "Top teacher(s)", "Any capability match", "Math match"], summary
        ),
        section_id="answer-key-check",
        description=(
            "Llama deferred. Exact ties are shown together; "
            "tied maxima do not identify a unique teacher."
        ),
    )
    body += g.chart_grid(charts)
    body += "".join(tables)
    g.write_report(
        ROOT / "final_report.html",
        document("OMI-2 reference NLL · eight public students", body),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
