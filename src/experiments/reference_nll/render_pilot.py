# ruff: noqa: E501
"""Render saved batch pilot diagnostics locally."""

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

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "pilot_results.json").read_text())
    rows = data["measurements"]
    models = sorted({r["model"] for r in rows})
    baseline = {
        (r["model"], r["workload"]): r["examples_per_second"]
        for r in rows
        if r["batch_size"] == 1
    }
    tab = []
    charts = []
    for model in models:
        for batch in [1, 2, 4, 8, 16]:
            cells = [model.split("/")[-1], batch]
            for workload in ["representative", "longest"]:
                r = next(
                    (
                        r
                        for r in rows
                        if r["model"] == model
                        and r["workload"] == workload
                        and r["batch_size"] == batch
                    ),
                    None,
                )
                if r is None or r["status"] != "ok":
                    cells.extend(["Not tested" if r is None else "OOM", "—"])
                else:
                    cells.extend(
                        [
                            f"{r['examples_per_second'] / baseline[model, workload]:.2f}×",
                            f"{r['max_mean_nll_difference']:.5f}",
                        ]
                    )
            tab.append(cells)
    for workload in ["representative", "longest"]:
        traces = []
        for model in models:
            selected = [
                r
                for r in rows
                if r["model"] == model
                and r["workload"] == workload
                and r["status"] == "ok"
            ]
            traces.append(
                line_trace(
                    model.split("/")[-1],
                    [r["batch_size"] for r in selected],
                    [
                        r["examples_per_second"] / baseline[model, workload]
                        for r in selected
                    ],
                    value_label="Speedup",
                )
            )
        charts.append(
            chart_html(
                f"speed-{workload}",
                workload.capitalize(),
                traces,
                x_label="Batch size",
                y_label="Speedup versus batch 1",
            )
        )
    content = plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    content += toggle_section(
        "Batch pilot",
        table(
            [
                "Model",
                "Batch",
                "Representative speedup",
                "Max |ΔNLL|",
                "Longest speedup",
                "Max |ΔNLL|",
            ],
            tab,
        )
        + chart_grid(charts),
        section_id="pilot",
    )
    elapsed = max(t["finished"] for t in data["tasks"]) - min(
        t["created"] for t in data["tasks"]
    )
    content += toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Value"],
            [
                ["Elapsed", f"{elapsed:.1f} seconds; six concurrent H100 tasks"],
                ["Timing", "One timed pass after warmup; 16 examples per workload"],
                ["Workloads", "Length quantiles and 16 longest inputs; length sorted"],
                ["Precision", "BF16; both activation checkpointing settings off"],
                ["Batching", "Left padding; completion cap 2048; no EOS"],
                [
                    "NLL difference",
                    "Maximum absolute per-prompt mean NLL difference versus batch 1, nats/token",
                ],
                [
                    "Agreement threshold",
                    "0.002 nats/token; only batch 1 passes both workloads for every model",
                ],
                [
                    "Scope",
                    "Rough throughput pilot; timing uncertainty not estimated; main scoring paused",
                ],
                ["Provenance", data["tasks"][0]["commit_sha"]],
                ["Answer keys", "Unopened"],
            ],
        ),
        section_id="pilot-methods",
    )
    write_report(
        ROOT / "reports/batch_pilot.html",
        report_document("Reference NLL batch pilot", content),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
