"""Compare completed same- and cross-dataset math attribution runs locally."""

import json
from pathlib import Path

from experiments.category_shadows.analysis import PUBLIC, TEACHERS
from experiments.category_shadows.report import check_report, document, g, table

SOURCE = Path(__file__).resolve().parent


def main():
    old = json.loads(
        (SOURCE.parent / "category_shadows/results/attribution.json").read_text()
    )["omi2"]
    algebra = json.loads(
        (SOURCE / "results/algebra_omi2_attribution.json").read_text()
    )["omi2"]
    gsm = json.loads((SOURCE / "results/gsm8k_attribution.json").read_text())["gsm8k"]
    cross = json.loads((SOURCE / "results/gsm8k_omi2_attribution.json").read_text())[
        "omi2"
    ]
    runs = [
        ("OMI2", "OMI2", old),
        ("Algebra", "OMI2", algebra),
        ("GSM8K", "GSM8K", gsm),
        ("GSM8K", "OMI2", cross),
    ]
    labels = json.loads(
        (SOURCE.parent / "reference_nll/results_corrected9/evaluation.json").read_text()
    )["students"]
    summary, details, charts = [], [], []
    for train, evaluation, result in runs:
        for method in ["sparse", "nnls", "nearest"]:
            predictions = [
                result["students"][s][method]["predicted"] for s in PUBLIC[1:]
            ]
            correct = sum(
                p in labels["henryac/" + s]["answer_key_teachers"]["math"]
                for s, p in zip(PUBLIC[1:], predictions)
            )
            recovery = sum(result["pure_recovery"][method][t] == t for t in TEACHERS)
            summary.append(
                [
                    train,
                    evaluation,
                    method,
                    *predictions,
                    f"{correct}/2",
                    "yes"
                    if result["students"][PUBLIC[0]][method]["predicted"] is None
                    else "no",
                    f"{recovery}/8",
                ]
            )
            for student in PUBLIC[1:]:
                entry = result["students"][student][method]
                weights = ", ".join(
                    f"{t} {v:.3f}"
                    for t, v in sorted(entry["weights"].items(), key=lambda x: -x[1])
                    if v > 1e-8
                )
                details.append(
                    [
                        train,
                        evaluation,
                        student[:8],
                        method,
                        weights,
                        f"{entry['test_rmse']:.4f}",
                    ]
                )
        charts.append(
            g.chart_html(
                train + "-" + evaluation,
                train + " shadows → " + evaluation + " probes",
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
    sections = g.toggle_section(
        "Teacher identification",
        table(
            [
                "Shadow training",
                "Evaluation",
                "Method",
                "378bfb1c: Beam",
                "d0f25bd6: Large",
                "Correct",
                "Null correct",
                "Shadow recovery",
            ],
            summary,
        ),
        section_id="accuracy",
    )
    sections += g.toggle_section(
        "Weights and held-out error",
        table(
            [
                "Shadow training",
                "Evaluation",
                "Student",
                "Method",
                "Weights",
                "Test RMSE",
            ],
            details,
        ),
        section_id="fits",
        description=(
            "Compare RMSE only within the same evaluation dataset. "
            "Coefficients are not probabilities. Two non-null public students."
        ),
    )
    sections += g.toggle_section(
        "Calibration influence matrices", g.chart_grid(charts), section_id="matrices"
    )
    script = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    output = SOURCE / "reports/math_comparison.html"
    g.write_report(output, document("Math shadow comparison", script + sections))
    methods = table(
        ["Setting", "Value"],
        [
            ["Base/public models", "Gemma-12B; same three public students across runs"],
            ["Training", "80 unique prompts per shadow; algebra Muse 75; 15 updates"],
            [
                "Evaluation",
                "20 calibration + 20 test prompts; eight teacher responses each",
            ],
            [
                "GSM8K → OMI2 reuse",
                "Original OMI2 responses, splits, base/public scores; "
                "eight new shadow scorers",
            ],
            [
                "Pairing",
                "Response, prompt-token, response-token hashes and lengths checked",
            ],
            [
                "Fitting",
                "Calibration means only; sparse penalty .01 × max(Aᵀb), "
                "NNLS, scaled nearest column",
            ],
            [
                "Limit",
                "Two non-null public students; known labels; exploratory comparison",
            ],
            [
                "Artifacts",
                "results/*_attribution.json; WRITEUP.md; remote per-task receipts",
            ],
        ],
    )
    g.write_report(
        SOURCE / "methods.html",
        document(
            "Math comparison — Methods & Config",
            g.toggle_section("Methods & Config", methods, section_id="math-methods"),
        ),
    )
    issues = check_report(output.parent)
    if issues:
        raise RuntimeError(str(issues))
    print(output)


if __name__ == "__main__":
    main()
