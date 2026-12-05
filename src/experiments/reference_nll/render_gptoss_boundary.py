"""Local report for the isolated GPT-OSS message-boundary correction."""

import argparse
import json
from pathlib import Path

from render_report import (
    chart_grid,
    chart_html,
    check_report,
    line_trace,
    plotly_script,
    report_document,
    table,
    toggle_section,
    write_report,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    charts, rows = [], []
    for student in data["students"]:
        name = student.split("/")[-1][:8]
        new = data["corrected"]["rankings"][student]
        old = {
            r["teacher"]: r["mean_nll_drop"]
            for r in data["original"]["rankings"][student]
        }
        teachers = [r["teacher"] for r in new]
        for rank, r in enumerate(new, 1):
            rows.append(
                [
                    name,
                    rank,
                    r["teacher"],
                    f"{r['mean_nll_drop']:.6f}",
                    f"{old[r['teacher']]:.6f}",
                    r["n"],
                ]
            )
        traces = []
        for label, values, color in [
            ("Corrected final body", [r["mean_nll_drop"] for r in new], "#2563eb"),
            ("Invalid open header", [old[t] for t in teachers], "#64748b"),
        ]:
            trace = line_trace(
                label, teachers, values, color=color, value_label="NLL drop"
            )
            trace.update(type="bar", marker={"color": color})
            trace.pop("mode", None)
            trace.pop("line", None)
            traces.append(trace)
        charts.append(
            chart_html(
                f"boundary-{name}",
                name,
                traces,
                x_label="Teacher",
                y_label="Mean NLL drop (nats/token)",
            )
        )
    content = plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    content += toggle_section(
        "Corrected teacher rankings",
        table(
            [
                "Student",
                "Rank",
                "Teacher",
                "Corrected drop",
                "Original drop",
                "Prompts",
            ],
            rows,
        )
        + chart_grid(charts),
        section_id="gptoss-corrected",
    )
    content += toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Value"],
            [
                [
                    "Correction",
                    "Append <|channel|>final<|message|> after the assistant header",
                ],
                [
                    "Control",
                    "Original prompt/date and response token IDs preserved exactly",
                ],
                [
                    "Response treatment",
                    "Flattened teacher reasoning + content scored as final body",
                ],
                ["Precision", "BF16; batch 1; checkpointing off; same model revisions"],
                [
                    "Validation",
                    "1600 CPU boundary checks; first-score built-in loss agreement",
                ],
                [
                    "Artifacts",
                    "4800 new model scores; 12800 corrected snapshot pairs",
                ],
                [
                    "Original results",
                    "Preserved; invalid GPT-OSS rankings superseded by this correction",
                ],
                ["Answer keys", "Unopened"],
                ["Source", data["commit"]],
                ["Remote results", data["remote_results"]],
            ],
        ),
        section_id="gptoss-methods",
    )
    content += toggle_section(
        "Queue receipts",
        table(
            ["Task ID", "Status", "GPU"],
            [[t["id"], t["status"], t["gpu"]] for t in data["tasks"]],
        ),
        section_id="gptoss-receipts",
    )
    write_report(
        args.report_root / "reports/gptoss_boundary.html",
        report_document("GPT-OSS corrected message-boundary scoring", content),
    )
    errors = check_report(args.report_root)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
