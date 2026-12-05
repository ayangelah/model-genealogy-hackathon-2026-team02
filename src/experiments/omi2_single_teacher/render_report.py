# ruff: noqa: E501
"""Laptop-only reports using the shared graphing and text-edit utilities."""

import html
import importlib
import json
import sys

from common import ARTIFACTS, SOURCE, TEACHERS, rows

sys.path.insert(0, "/Users/clayjones/code/research-infra/graphing-utils")
g = importlib.import_module("research_graphing")
document = importlib.import_module("research_graphing.document").report_document
check_report = importlib.import_module("research_graphing.validation").check_report
COLORS = dict(
    zip(
        TEACHERS,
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


def table(headers, data):
    def cells(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<table><thead>"
        + cells(headers, "th")
        + "</thead><tbody>"
        + "".join(cells(r, "td") for r in data)
        + "</tbody></table>"
    )


def section(title, content, identifier, description=None):
    return g.toggle_section(
        title, content, section_id=identifier, description=description
    )


def heatmap(identifier, title, values, y=TEACHERS, x=TEACHERS):
    return g.chart_html(
        identifier,
        title,
        [
            dict(
                type="heatmap",
                x=x,
                y=y,
                z=values,
                colorscale="RdBu",
                reversescale=True,
                zmid=0,
                showscale=True,
                showlegend=False,
            )
        ],
        x_label="Training teacher",
        y_label="Probe teacher",
        show_legend=False,
    )


def main():
    config = json.loads((SOURCE / "config.json").read_text())
    status_path = ARTIFACTS / "status.json"
    status = (
        json.loads(status_path.read_text()) if status_path.exists() else {"tasks": []}
    )
    script = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    task_rows = []
    metrics = {}
    pilot = []
    superseded = {t.get("supersedes_task_id") for t in status["tasks"]}
    for task in status["tasks"]:
        root = ARTIFACTS / "tasks" / task["id"]
        p = root / "progress.json"
        progress = json.loads(p.read_text()) if p.exists() else {}
        detail = (
            (str(progress.get("step", 0)) + "/24 updates")
            if progress.get("stage") == "training"
            else (str(progress.get("scored", 0)) + "/576 scores")
            if progress.get("stage") == "scoring"
            else "—"
        )
        task_rows.append(
            [
                task["name"],
                "Superseded before execution"
                if task["id"] in superseded
                else task["status"],
                detail,
                task["id"],
            ]
        )
        if (root / "training.jsonl").exists():
            metrics[task["teacher"]] = rows(root / "training.jsonl")
        if task["stage"] == "pilot" and (root / "validation.jsonl").exists():
            pilot = rows(root / "validation.jsonl")
    progress_body = script + section(
        "Queue", table(["Task", "Status", "Progress", "ID"], task_rows), "queue"
    )
    charts = []
    for field, title, axis in [
        ("loss", "Training loss", "NLL (nats/token)"),
        ("unclipped_grad_norm", "Gradient norm", "Unclipped L2 norm"),
        ("learning_rate", "Learning rate", "Learning rate"),
    ]:
        traces = [
            dict(
                type="scatter",
                mode="lines",
                name=t,
                x=[r["step"] for r in records],
                y=[r[field] for r in records],
                line=dict(color=COLORS[t]),
            )
            for t, records in metrics.items()
        ]
        charts.append(
            g.chart_html(
                "training-" + field,
                title,
                traces,
                x_label="Optimizer step",
                y_label=axis,
            )
        )
    progress_body += section("Training", g.chart_grid(charts), "training")
    gpu_traces = []
    history_path = ARTIFACTS / "gpu_history.jsonl"
    if history_path.exists():
        history = rows(history_path)
        start = history[0]["time"]
        identities = sorted({r["index"] for h in history for r in h["gpus"]})
        for index in identities:
            points = [
                (h["time"], r)
                for h in history
                for r in h["gpus"]
                if r["index"] == index
            ]
            gpu_traces.append(
                dict(
                    type="scatter",
                    mode="lines",
                    name="Shared host GPU " + index,
                    x=[(t - start) / 60 for t, r in points],
                    y=[float(r["compute"]) for t, r in points],
                    customdata=[
                        g.local_time(t, "America/Los_Angeles") for t, r in points
                    ],
                    hovertemplate="%{customdata}<br>GPU: %{y:.0f}%<extra>%{fullData.name}</extra>",
                )
            )
    progress_body += section(
        "Infrastructure",
        g.chart_grid(
            [
                g.chart_html(
                    "gpu-utilization",
                    "GPU utilization",
                    gpu_traces,
                    x_label="Elapsed minutes",
                    y_label="GPU compute (%)",
                    caption="Queue-assigned GPU telemetry will appear when available.",
                ),
                g.chart_html(
                    "cost",
                    "Experiment cost",
                    [],
                    x_label="Elapsed time",
                    y_label="USD",
                    caption="Existing shared host; no new rental. Host billing rate unavailable; total cost is not estimated.",
                ),
            ]
        ),
        "infrastructure",
    )
    if pilot:
        progress_body += section(
            "Pilot validation",
            table(
                [
                    "Check",
                    "Teacher",
                    "NLL error",
                    "Gradient relative error",
                    "Peak GiB",
                ],
                [
                    [
                        r["stage"],
                        r["teacher"],
                        f"{r['max_error']:.6f}" if "max_error" in r else "—",
                        f"{r['gradient_relative_l2']:.6f}"
                        if "gradient_relative_l2" in r
                        else "—",
                        f"{r['peak_memory_gib']:.2f}"
                        if "peak_memory_gib" in r
                        else "—",
                    ]
                    for r in pilot
                ],
            ),
            "pilot",
        )
    g.write_report(
        SOURCE / "in_progress.html",
        document("Old OMI-2 · Single-teacher baselines", progress_body),
    )
    methods = section(
        "Methods & Config",
        table(
            ["Setting", "Value"],
            [
                ["Base", config["base"]["repo"]],
                ["Revision", config["base"]["revision"]],
                [
                    "Public students",
                    ", ".join(s.split("/")[1][:8] for s in config["students"]),
                ],
                [
                    "Selection",
                    "Gemma 12B and 31B tie at three public students; choose 12B for speed",
                ],
                [
                    "Data",
                    "Old OMI-2; 200 prompts, eight teacher completions per prompt",
                ],
                [
                    "Split",
                    "128 train / 32 calibration / 40 test; same prompt IDs across teachers",
                ],
                [
                    "Distillation",
                    "LoRA rank 16, alpha 32, q/k/v/o text attention; 3 epochs, 24 updates",
                ],
                [
                    "Optimizer",
                    "AdamW 1e-4 constant; effective batch 16; microbatch 1; clip 1.0",
                ],
                [
                    "Precision",
                    "BF16 backbone, FP32 adapters; checkpointing off for backbone and head",
                ],
                [
                    "Objective",
                    "Mean completion NLL per example; equal example weighting; first 2048 response tokens",
                ],
                [
                    "Attribution",
                    "A[k,j] = mean(base NLL − shadow-j NLL) on teacher-k calibration responses",
                ],
                [
                    "Public fit",
                    "b[k] = cached mean(base NLL − public NLL); fit nonnegative w to A w ≈ b",
                ],
                [
                    "Held-out test",
                    "Apply fixed calibration weights to independent A_test; compare with b_test",
                ],
                [
                    "Alternatives",
                    "Scaled nearest pure baseline; nonnegative L1 penalty at 0.01 of max Aᵀb",
                ],
                [
                    "Uncertainty",
                    "1000 paired prompt bootstraps; leave-one-teacher-out test error is diagnostic",
                ],
                [
                    "Controls",
                    "Known pure-teacher recovery; matched public untrained copy; raw NLL/ranks/wins",
                ],
                [
                    "Cache integrity",
                    "Exact response/token hashes and pinned revisions; no new public-model scoring",
                ],
                [
                    "Provenance",
                    "Task IDs and source commits in recovered artifacts; hashes in config.json",
                ],
            ],
        ),
        "methods",
    )
    methods += section(
        "Interpretation limits",
        table(
            ["Caveat"],
            [[c] for c in config["caveats"]]
            + [
                [
                    "Pure baselines alone do not validate mixture proportions or minority-teacher sensitivity."
                ],
                [
                    "One null control and two distilled public students cannot calibrate a reliable false-positive rate."
                ],
                ["No other domains are evaluated in this old-OMI-2-only run."],
            ],
        ),
        "limits",
    )
    g.write_report(
        SOURCE / "methods.html", document("Old OMI-2 · Methods & Config", methods)
    )
    path = SOURCE / "results/evaluation.json"
    if not path.exists():
        final = section(
            "Results",
            table(
                ["Status"],
                [
                    [
                        "Pending: eight trained and scored pure-teacher baselines required."
                    ]
                ],
            ),
            "results",
        )
    else:
        r = json.loads(path.read_text())
        final = script + section(
            "Teacher influence",
            g.chart_grid(
                [
                    heatmap(
                        "matrix-calibration",
                        "Calibration influence matrix",
                        r["calibration_matrix"],
                    ),
                    heatmap(
                        "matrix-test", "Held-out influence matrix", r["test_matrix"]
                    ),
                ]
            ),
            "influence",
        )
        final += section(
            "Identifiability",
            g.chart_grid(
                [
                    heatmap(
                        "column-cosine",
                        "Baseline fingerprint similarity",
                        r["column_cosine"],
                    ),
                    g.chart_html(
                        "singular-values",
                        "Calibration singular values",
                        [
                            dict(
                                name="Singular value",
                                type="scatter",
                                mode="lines",
                                x=list(range(1, 9)),
                                y=r["singular_values"],
                            )
                        ],
                        x_label="Component",
                        y_label="Singular value",
                    ),
                ]
            )
            + table(
                ["Metric", "Value"],
                [
                    [
                        "Condition number",
                        f"{r['condition_number']:.2f}"
                        if r["condition_number"]
                        else "Singular",
                    ]
                ],
            ),
            "identifiability",
        )
        final += section(
            "Known pure teachers",
            table(
                [
                    "Training teacher",
                    "Raw NLL top",
                    "Nearest baseline",
                    "NNLS top",
                    "Relative residual",
                ],
                [
                    [
                        v["teacher"],
                        v["raw_nll_top"],
                        v["nearest"],
                        v["nnls_top"],
                        f"{v['relative_residual']:.3f}",
                    ]
                    for v in r["pure_recovery"]
                ],
            ),
            "pure",
        )
        summary = []
        for student, v in r["public"].items():
            short = student.split("/")[-1][:8]
            summary.append(
                [
                    short,
                    ", ".join(v["math_teachers"]) or "None",
                    v["raw_nll_top"] or "None",
                    v["prompt_rank_top"] or "None",
                    v["nearest"] or "None",
                    v["nnls_top"] or "None",
                    v["sparse_top"] or "None",
                    f"{v['test_relative_residual']:.3f}",
                ]
            )
            traces = [
                dict(
                    type="bar",
                    name=t,
                    x=[t],
                    y=[v["weights"][i]],
                    marker=dict(color=COLORS[t]),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[max(0, v["weight_ci95"][i][1] - v["weights"][i])],
                        arrayminus=[max(0, v["weights"][i] - v["weight_ci95"][i][0])],
                    ),
                )
                for i, t in enumerate(TEACHERS)
            ]
            figures = [
                g.chart_html(
                    "weights-" + short,
                    short + " · Influence coefficients",
                    traces,
                    x_label="Training teacher",
                    y_label="NNLS coefficient",
                    caption="Paired bootstrap 95% intervals; coefficients are not training-data proportions.",
                ),
                g.chart_html(
                    "fit-" + short,
                    short + " · Held-out reconstruction",
                    [
                        dict(
                            type="scatter",
                            mode="lines",
                            name=name,
                            x=TEACHERS,
                            y=v[key],
                        )
                        for name, key in [
                            ("Observed public student", "test_fingerprint"),
                            ("Pure-baseline reconstruction", "test_reconstruction"),
                        ]
                    ],
                    x_label="Probe teacher",
                    y_label="NLL drop (nats/token)",
                ),
            ]
            coeff_table = table(
                [
                    "Teacher",
                    "Weight",
                    "95% interval",
                    "Bootstrap top frequency",
                    "Exclusion Δ test error",
                ],
                [
                    [
                        t,
                        f"{v['weights'][i]:.4f}",
                        f"[{v['weight_ci95'][i][0]:.4f}, {v['weight_ci95'][i][1]:.4f}]",
                        f"{v['bootstrap_top_frequency'][t]:.1%}",
                        f"{v['leave_teacher_out_test_error_increase'][i]:.4f}",
                    ]
                    for i, t in enumerate(TEACHERS)
                ],
            )
            final += section(
                short,
                g.chart_grid(figures) + coeff_table,
                "student-" + short,
                description="Math teachers: "
                + (", ".join(v["math_teachers"]) or "None (untrained control)"),
            )
        final = (
            script
            + section(
                "Matched public students",
                table(
                    [
                        "Student",
                        "Math label",
                        "Raw NLL",
                        "Prompt rank",
                        "Nearest",
                        "NNLS",
                        "Sparse",
                        "Test residual / null",
                    ],
                    summary,
                ),
                "public-summary",
                description="Two distilled students and one no-teacher control. Lower held-out residual is better; 1.0 equals predicting no NLL shift.",
            )
            + final.removeprefix(script)
        )
    g.write_report(
        SOURCE / "final_report.html", document("Old OMI-2 · Attribution results", final)
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError("\n".join(errors))
    print(json.dumps(dict(reports="validated", final_results=path.exists())))


if __name__ == "__main__":
    main()
