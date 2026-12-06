# ruff: noqa: E501
"""Softmax of pooled reference-minus-student NLL improvements; no label fitting."""

import json
import math
from statistics import mean

from common import DATASETS, SOURCE, TEACHERS, atomic, digest
from dirichlet_scores import brier
from laptop import ARTIFACTS
from render_report import check_report, document, g, table


def softmax(scores, temperature=1.0):
    if (
        not scores
        or temperature <= 0
        or not math.isfinite(temperature)
        or not all(math.isfinite(x) for x in scores)
    ):
        raise ValueError("Finite scores and positive finite temperature required")
    maximum = max(scores)
    weights = [math.exp((x - maximum) / temperature) for x in scores]
    return [w / sum(weights) for w in weights]


def calculate(rankings, keys):
    teachers = list(TEACHERS)
    categories = list(dict.fromkeys(DATASETS.values()))
    cells, combined = {}, {}
    for student, datasets in rankings.items():
        assert set(datasets) == set(DATASETS)
        cells[student], combined[student] = {}, {}
        for dataset, row in datasets.items():
            assert row["n"] == row["expected"] == 20
            indexed = {r["teacher"]: r for r in row["rankings"]}
            assert set(indexed) == set(teachers) and len(row["rankings"]) == len(
                teachers
            )
            cells[student][dataset] = dict(
                n=row["n"],
                mean_nll_drop=[indexed[t]["mean_nll_drop"] for t in teachers],
            )
        for category in categories:
            members = [cells[student][d] for d, c in DATASETS.items() if c == category]
            assert len(members) == 2
            n = sum(r["n"] for r in members)
            scores = [
                sum(r["n"] * r["mean_nll_drop"][i] for r in members) / n
                for i in range(len(teachers))
            ]
            probabilities = softmax(scores)
            labels = [
                int(keys[student]["ground_truth"][category][t] > 0) for t in teachers
            ]
            combined[student][category] = dict(
                n=n,
                mean_nll_drop=scores,
                probabilities=probabilities,
                target=labels,
                brier=brier(probabilities, labels),
                uniform_brier=brier([1 / 8] * 8, labels),
            )
    rows = [r for ds in combined.values() for r in ds.values()]
    return dict(
        temperature=1.0,
        teachers=teachers,
        datasets=cells,
        categories=combined,
        overall=dict(
            category_brier=mean(r["brier"] for r in rows),
            uniform_brier=mean(r["uniform_brier"] for r in rows),
            category_predictions=len(rows) * len(teachers),
            no_teacher_categories=sum(not any(r["target"]) for r in rows),
            multi_teacher_categories=sum(sum(r["target"]) > 1 for r in rows),
        ),
        by_student={
            s: mean(r["brier"] for r in ds.values()) for s, ds in combined.items()
        },
        by_category={
            c: mean(ds[c]["brier"] for ds in combined.values()) for c in categories
        },
    )


def main():
    ranks_path = ARTIFACTS / "baseline20_student_rankings.json"
    labels_path = ARTIFACTS / "baseline20_final_labels.json"
    result = calculate(
        json.loads(ranks_path.read_text()),
        json.loads(labels_path.read_text())["answer_keys"],
    )
    assert len(result["datasets"]) == 9
    result["provenance"] = dict(
        nll_summary_sha256=digest(ranks_path.read_bytes()),
        labels_sha256=digest(labels_path.read_bytes()),
    )
    result["definitions"] = dict(
        score="Per prompt and teacher: reference completion NLL − student completion NLL, in nats/token; positive is a student likelihood improvement.",
        pooling="Pool both datasets (40 prompts per category). Average per-prompt NLL improvements with equal prompt weights. Includes every prompt; no rank counting or tie exclusion.",
        transformation="p_t = exp(Δ_t/T) / sum_j exp(Δ_j/T), T=1 nat/token. Stable softmax of pooled mean improvements; equivalently normalized geometric-mean per-token likelihood ratios.",
        rationale="Exponentiation maps continuous log-likelihood improvements to positive relative weights. A count-based conjugate update does not apply to these continuous scores.",
        temperature="Fixed at 1 before evaluation; not fitted or selected using answer keys. Sample size is not used to sharpen the softmax; these are not independent log Bayes factors.",
        brier="Mean squared error over 288 binary teacher-presence labels (answer-key amount > 0). Zero-teacher and multi-teacher categories included without target normalization.",
        caveat="Relative teacher weights sum to one. They are uncalibrated presence estimates, not a Bayesian posterior over distillation history. No-teacher and multiple-teacher cases cannot be represented as mutually exclusive outcomes.",
    )
    atomic(SOURCE / "results/nll_softmax.json", result)
    overall = result["overall"]
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    body += g.toggle_section(
        "Brier score · lower is better",
        table(
            ["Estimate", "Brier", "Binary predictions"],
            [
                [
                    "Pooled NLL · softmax T=1",
                    f"{overall['category_brier']:.6f}",
                    overall["category_predictions"],
                ],
                [
                    "Uniform baseline (1/8)",
                    f"{overall['uniform_brier']:.6f}",
                    overall["category_predictions"],
                ],
            ],
        ),
        section_id="brier",
    )
    body += g.toggle_section(
        "Brier by topic",
        table(
            ["Category", "Brier"],
            [[c, f"{v:.6f}"] for c, v in result["by_category"].items()],
        ),
        section_id="category-scores",
    )
    total_error = sum(result["by_student"].values())
    student_order = sorted(
        result["by_student"], key=result["by_student"].get, reverse=True
    )
    body += g.toggle_section(
        "Error by student · highest first",
        table(
            [
                "Student",
                "Brier",
                "Share of total error",
                "Reasoning",
                "Math",
                "Instruction following",
                "Agentic",
            ],
            [
                [
                    s[:8],
                    f"{result['by_student'][s]:.6f}",
                    f"{100 * result['by_student'][s] / total_error:.1f}%",
                ]
                + [
                    f"{result['categories'][s][c]['brier']:.6f}"
                    for c in ["reasoning", "math", "IF", "agentic"]
                ]
                for s in student_order
            ],
        ),
        section_id="student-error",
    )
    charts = []
    for student, categories in result["categories"].items():
        charts.append(
            g.chart_html(
                "nll-probability-" + student,
                student[:8] + " · category probabilities",
                [
                    dict(
                        type="heatmap",
                        x=result["teachers"],
                        y=list(categories),
                        z=[r["probabilities"] for r in categories.values()],
                        zmin=0,
                        zmax=1,
                        colorscale="Blues",
                    )
                ],
                x_label="Teacher",
                y_label="Category",
                height=260,
            )
        )
        content = g.toggle_section(
            "Distillation teachers · answer key",
            table(
                ["Category", "Teachers distilled from"],
                [
                    [
                        {"IF": "Instruction following"}.get(c, c.title()),
                        ", ".join(
                            t
                            for t, present in zip(
                                result["teachers"], r["target"], strict=True
                            )
                            if present
                        )
                        or "None",
                    ]
                    for c, r in categories.items()
                ],
            ),
            section_id="distillation-" + student,
        )
        content += table(
            ["Category"] + result["teachers"],
            [
                [c] + [f"{p:.4f}" for p in r["probabilities"]]
                for c, r in categories.items()
            ],
        )
        content += table(
            ["Pooled mean NLL improvement", "Prompts"] + result["teachers"],
            [
                [c, r["n"]] + [f"{v:+.5f}" for v in r["mean_nll_drop"]]
                for c, r in categories.items()
            ],
        )
        body += g.toggle_section(
            f"Student {student} · Brier {result['by_student'][student]:.6f} · {100 * result['by_student'][student] / total_error:.1f}% of total error",
            content,
            section_id="student-" + student,
        )
    body += g.chart_grid(charts)
    method_rows = [[k, v] for k, v in result["definitions"].items()]
    method_rows += [
        [
            "Coverage",
            "9 students × 8 datasets × 20 prompts; all eight teachers and paired references complete",
        ],
        [
            "Zero/multiple teacher categories",
            f"{overall['no_teacher_categories']} zero-positive and {overall['multi_teacher_categories']} multi-positive cells included without renormalizing targets",
        ],
        ["Provenance", json.dumps(result["provenance"])],
        [
            "Evaluation scope",
            "Public answer keys were already inspected. Temperature fixed at 1; no fitting or calibration on these labels.",
        ],
    ]
    body += g.toggle_section(
        "Methods & Config",
        table(["Setting", "Definition"], method_rows),
        section_id="methods",
    )
    g.write_report(
        SOURCE / "reports/nll_softmax.html",
        document("NLL improvements · teacher probabilities and Brier score", body),
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError(errors)
    print(json.dumps({"overall": overall, "by_category": result["by_category"]}))


if __name__ == "__main__":
    main()
