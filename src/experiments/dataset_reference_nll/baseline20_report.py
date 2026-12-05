# ruff: noqa: E501
"""Student-first teacher rankings and prompt wins from the 20-point baseline."""

import json

from common import DATASETS, SOURCE, TEACHERS, atomic, model_configs
from laptop import ARTIFACTS
from render_report import NAMES, check_report, document, g, table


def summarize(student_rows, reference_rows, prompts):
    def index(rows):
        result = {(r["teacher"], r["prompt_id"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate scores")
        return result

    student, reference = index(student_rows), index(reference_rows)
    common = [
        p
        for p in prompts
        if all((t, p) in student and (t, p) in reference for t in TEACHERS)
    ]
    if not common:
        return dict(n=0, expected=len(prompts), rankings=[])
    values = {t: [] for t in TEACHERS}
    wins = dict.fromkeys(TEACHERS, 0)
    ties = dict.fromkeys(TEACHERS, 0)
    for p in common:
        drops = {}
        for t in TEACHERS:
            s, r = student[t, p], reference[t, p]
            for key in [
                "input_ids_sha256",
                "response_ids_sha256",
                "response_sha256",
                "tokenizer",
                "response_tokens",
            ]:
                if s[key] != r[key]:
                    raise ValueError("Mismatched pair: " + key)
            drops[t] = r["nll"] - s["nll"]
            values[t].append(s["nll"])
        best = max(drops.values())
        leaders = [t for t, v in drops.items() if abs(v - best) <= 1e-8]
        for t in leaders:
            (wins if len(leaders) == 1 else ties)[t] += 1
    ranks = []
    for t in TEACHERS:
        drop = sum(reference[t, p]["nll"] - student[t, p]["nll"] for p in common) / len(
            common
        )
        ranks.append(
            dict(
                teacher=t,
                mean_nll_drop=drop,
                mean_student_nll=sum(values[t]) / len(common),
                wins=wins[t],
                tied_wins=ties[t],
            )
        )
    ranks.sort(key=lambda x: -x["mean_nll_drop"])
    for r in ranks:
        r["rank"] = 1 + sum(
            x["mean_nll_drop"] > r["mean_nll_drop"] + 1e-8 for x in ranks
        )
    return dict(n=len(common), expected=len(prompts), rankings=ranks)


def main():
    snapshot = json.loads((ARTIFACTS / "baseline20_snapshot.json").read_text())
    configs = model_configs()
    scores = {
        t["model_name"]: t.get("scores", [])
        for t in snapshot["tasks"]
        if t["status"] in ["running", "succeeded"]
    }
    prompts = snapshot["files"]["selection.json"]["prompts"]
    annotations = json.loads((ARTIFACTS / "baseline20_final_labels.json").read_text())
    categories = {
        "reasoning": "Reasoning",
        "math": "Math",
        "IF": "Instruction following",
        "agentic": "Agentic",
    }
    result = {}
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    for student, cfg in configs.items():
        if student.startswith("ref-"):
            continue
        ref = next(
            n
            for n, c in configs.items()
            if n.startswith("ref-") and c["model"]["repo"] == cfg["tokenizer"]["repo"]
        )
        result[student] = {}
        ground_truth = annotations["answer_keys"][student]["ground_truth"]
        content = g.toggle_section(
            "Fine-tuning teachers · answer key",
            table(
                ["Category", "Datasets", "Fine-tuning teachers"],
                [
                    [
                        label,
                        ", ".join(
                            NAMES[d] for d, c in DATASETS.items() if c == category
                        ),
                        ", ".join(
                            t
                            for t, amount in ground_truth[category].items()
                            if amount > 0
                        )
                        or "None",
                    ]
                    for category, label in categories.items()
                ],
            ),
            section_id="teachers-" + student,
        )
        for d in DATASETS:
            data = summarize(
                [r for r in scores.get(student, []) if r["dataset"] == d],
                [r for r in scores.get(ref, []) if r["dataset"] == d],
                prompts[d],
            )
            result[student][d] = data
            caption = f"{categories[DATASETS[d]]} · {NAMES[d]} · {data['n']}/20 shared prompts"
            if data["n"] < 20:
                caption += " · provisional"
            rows = [
                [
                    r["rank"],
                    r["teacher"],
                    f"{r['mean_nll_drop']:+.5f}",
                    f"{r['mean_student_nll']:.5f}",
                    r["wins"],
                    r["tied_wins"],
                ]
                for r in sorted(
                    data["rankings"],
                    key=lambda r: (-r["wins"], -r["mean_nll_drop"], r["teacher"]),
                )
            ]
            content += g.toggle_section(
                caption,
                table(
                    [
                        "NLL rank",
                        "Teacher",
                        "Mean NLL improvement ↑",
                        "Mean student NLL ↓",
                        "Outright wins",
                        "Tied wins",
                    ],
                    rows,
                )
                if rows
                else "<p>Pending paired scores for all eight teachers.</p>",
                section_id="s-" + student + "-" + d,
            )
        body += g.toggle_section(
            "Student " + student, content, section_id="student-" + student
        )
    charts = []
    for student, datasets in result.items():
        charts.append(
            g.chart_html(
                "wins-" + student,
                student[:8] + " · outright wins",
                [
                    dict(
                        type="heatmap",
                        x=list(TEACHERS),
                        y=[NAMES[d] for d in DATASETS],
                        z=[
                            [
                                next(
                                    (
                                        r["wins"]
                                        for r in datasets[d]["rankings"]
                                        if r["teacher"] == t
                                    ),
                                    None,
                                )
                                for t in TEACHERS
                            ]
                            for d in DATASETS
                        ],
                        zmin=0,
                        zmax=20,
                        colorscale="Blues",
                    )
                ],
                x_label="Teacher",
                y_label="Dataset",
                height=300,
                caption="Counts use only prompts scored for all eight teachers; see tables for coverage.",
            )
        )
    body += g.chart_grid(charts)
    body += g.toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Definition"],
            [
                [
                    "Ranking",
                    "Tables sort by outright wins descending, breaking ties by mean NLL improvement descending. NLL rank retains the original mean(reference NLL − student NLL) ranking. Raw student NLL is also shown.",
                ],
                [
                    "Win",
                    "A prompt where a teacher has the highest reference-minus-student NLL improvement among all eight teachers.",
                ],
                [
                    "Ties",
                    "Differences within 1e-8 are ties. Outright wins exclude ties; tied wins count each teacher participating in a tied maximum.",
                ],
                [
                    "Coverage",
                    "Every ranking and win count within a dataset uses the same prompts scored by all eight teachers on both student and reference. Partial sets are length-biased and provisional.",
                ],
                [
                    "Baseline",
                    "20 shared prompts per dataset, reused reasoning responses. Availability-biased convenience sample.",
                ],
                [
                    "Answer key",
                    "Fine-tuning teacher annotations come from public answer keys, read at the user's explicit request before all 70B scoring finished. Rankings and wins are computed independently of labels; final evaluation remains separate.",
                ],
            ],
        ),
        section_id="methods",
    )
    atomic(ARTIFACTS / "baseline20_student_rankings.json", result)
    g.write_report(
        SOURCE / "reports/baseline20_results.html",
        document("20-point baseline · rankings by student", body),
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError(errors)
    print(
        json.dumps({s: {d: r["n"] for d, r in ds.items()} for s, ds in result.items()})
    )


if __name__ == "__main__":
    main()
