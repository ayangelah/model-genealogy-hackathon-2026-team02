# ruff: noqa: E501
"""Dirichlet posterior means from outright wins; binary teacher-presence Brier."""

import json
from statistics import mean

from common import DATASETS, SOURCE, TEACHERS, atomic, digest
from laptop import ARTIFACTS
from render_report import check_report, document, g, table


def posterior(counts, alpha=2):
    if alpha <= 0 or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Positive alpha and nonnegative integer counts required")
    updated = [alpha + n for n in counts]
    return updated, [a / sum(updated) for a in updated]


def brier(probabilities, labels):
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Equal nonempty vectors required")
    return mean((p - y) ** 2 for p, y in zip(probabilities, labels, strict=True))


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
            assert len(indexed) == len(row["rankings"]) == len(teachers)
            counts = [indexed[t]["wins"] for t in teachers]
            assert sum(counts) <= row["n"]
            parameters, probabilities = posterior(counts)
            labels = [
                int(keys[student]["ground_truth"][DATASETS[dataset]][t] > 0)
                for t in teachers
            ]
            cells[student][dataset] = dict(
                counts=counts,
                posterior_alpha=parameters,
                probabilities=probabilities,
                target=labels,
                brier=brier(probabilities, labels),
                uniform_brier=brier([1 / len(teachers)] * len(teachers), labels),
                tied_prompts_excluded=row["n"] - sum(counts),
            )
        for category in categories:
            members = [cells[student][d] for d, c in DATASETS.items() if c == category]
            assert len(members) == 2 and members[0]["target"] == members[1]["target"]
            counts = [
                sum(r["counts"][i] for r in members) for i in range(len(teachers))
            ]
            parameters, raw_probabilities = posterior(counts)
            probabilities = [0.0 if p < 0.1 else p for p in raw_probabilities]
            combined[student][category] = dict(
                counts=counts,
                posterior_alpha=parameters,
                raw_probabilities=raw_probabilities,
                threshold=0.1,
                unthresholded_brier=brier(raw_probabilities, members[0]["target"]),
                probabilities=probabilities,
                target=members[0]["target"],
                brier=brier(probabilities, members[0]["target"]),
                uniform_brier=members[0]["uniform_brier"],
            )
    category_rows = [r for ds in combined.values() for r in ds.values()]
    dataset_rows = [r for ds in cells.values() for r in ds.values()]
    return dict(
        alpha_per_teacher=2,
        teachers=teachers,
        datasets=cells,
        categories=combined,
        overall={
            "category_brier": mean(r["brier"] for r in category_rows),
            "pooled_unthresholded_brier": mean(
                r["unthresholded_brier"] for r in category_rows
            ),
            "zeroed_predictions": sum(
                p < 0.1 for r in category_rows for p in r["raw_probabilities"]
            ),
            "dataset_brier": mean(r["brier"] for r in dataset_rows),
            "uniform_brier": mean(r["uniform_brier"] for r in category_rows),
            "category_predictions": len(category_rows) * len(teachers),
            "dataset_predictions": len(dataset_rows) * len(teachers),
            "no_teacher_categories": sum(not any(r["target"]) for r in category_rows),
            "multi_teacher_categories": sum(
                sum(r["target"]) > 1 for r in category_rows
            ),
        },
        by_student={
            s: mean(r["brier"] for r in ds.values()) for s, ds in combined.items()
        },
        by_category={
            c: mean(ds[c]["brier"] for ds in combined.values()) for c in categories
        },
        by_dataset={d: mean(ds[d]["brier"] for ds in cells.values()) for d in DATASETS},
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
        rank_counts_sha256=digest(ranks_path.read_bytes()),
        labels_sha256=digest(labels_path.read_bytes()),
    )
    result["definitions"] = dict(
        count="Outright per-prompt rank-1 wins; tied prompts excluded",
        prior="Independent Dirichlet(2,...,2) over eight teachers in each student/category cell, applied once after pooling",
        posterior="Dirichlet(2 + wins_t); mean = (2 + wins_t)/(16 + sum(wins))",
        category="Add both datasets’ outright-win counts, then update one prior. Set posterior means strictly below 0.1 to zero; do not renormalize.",
        brier="Mean squared error over all student/category/teacher binary presence labels; amount > 0",
        caveat="Raw posterior means sum to one; thresholded scores need not. Presence labels can have zero or multiple positives. These are win-share estimates used as presence probabilities, not calibrated inclusion probabilities.",
    )
    atomic(SOURCE / "results/dirichlet_alpha2.json", result)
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
                    "Pooled category · below 0.1 → 0",
                    f"{overall['category_brier']:.6f}",
                    overall["category_predictions"],
                ],
                [
                    "Pooled category · before threshold",
                    f"{overall['pooled_unthresholded_brier']:.6f}",
                    overall["category_predictions"],
                ],
                [
                    "Uniform prior (1/8)",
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
                "posterior-" + student,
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
            ["Pooled counts", "Total outright wins"] + result["teachers"],
            [[c, sum(r["counts"])] + r["counts"] for c, r in categories.items()],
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
            "Public answer keys were already inspected. Alpha=2 specified by user; no fitting or calibration on these labels.",
        ],
    ]
    body += g.toggle_section(
        "Methods & Config",
        table(["Setting", "Definition"], method_rows),
        section_id="methods",
    )
    g.write_report(
        SOURCE / "reports/dirichlet_alpha2.html",
        document("Dirichlet α=2 · teacher probabilities and Brier score", body),
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError(errors)
    print(json.dumps({"overall": overall, "by_category": result["by_category"]}))


if __name__ == "__main__":
    main()
