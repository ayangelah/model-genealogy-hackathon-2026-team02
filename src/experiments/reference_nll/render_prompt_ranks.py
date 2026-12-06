# ruff: noqa: E501
"""Render post-hoc same-prompt rank and win comparisons, locally."""

import json

from render_final import COLORS, ROOT, check_report, document, g, table


def main():
    result = json.loads(
        (ROOT / "results_corrected9/prompt_rank_summary.json").read_text()
    )
    keys = json.loads((ROOT / "results_corrected9/evaluation.json").read_text())[
        "students"
    ]
    names = {
        "mean_nll_drop": "Mean NLL drop",
        "mean_rank": "Average prompt rank",
        "most_wins": "Most prompt wins",
    }
    summary = [
        [names[m], f"{r['any_hits']}/7", f"{r['math_hits']}/7"]
        for m, r in result["comparison"].items()
    ]
    summary.append(["Always predict Beam", "4/7", "3/7"])
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    body += g.toggle_section(
        "Answer-key comparison",
        table(
            ["Method", "Any-capability hit", "Math hit"],
            summary,
        ),
        section_id="comparison",
        description="Both rank methods choose Beam for every distilled student. Two no-teacher controls remain eight-way ties.",
    )
    student_summary = []
    top_wins_summary = []
    sections = []
    for student, stats in result["students"].items():
        short = student.split("/")[-1][:8]
        rows = stats["teachers"]
        by_wins = sorted(rows, key=lambda r: (-r["win_count"], r["teacher"]))
        if len({r["win_count"] for r in rows}) == 1:
            top_cells = [
                f"8-way tie: {by_wins[0]['win_count']:g} fractional wins each",
                "—",
                "—",
            ]
        else:
            top_cells = []
            for r in by_wins[:3]:
                tied = [
                    x["teacher"] for x in by_wins if x["win_count"] == r["win_count"]
                ]
                top_cells.append(
                    f"{', '.join(tied)}: {r['win_count']:g}/200 ({r['win_rate']:.1%})"
                )
        top_wins_summary.append([short, *top_cells])
        truth = keys[student]
        preds = stats["predictions"]

        def label(method):
            return preds[method][0] if len(preds[method]) == 1 else "8-way tie"

        best = next(r for r in rows if r["teacher"] == preds["mean_rank"][0])
        student_summary.append(
            [
                short,
                label("mean_nll_drop"),
                label("mean_rank"),
                f"{best['mean_rank']:.3f}",
                label("most_wins"),
                f"{max(r['win_count'] for r in rows):g}/200",
                "; ".join(cell for cell in top_cells if cell != "—"),
                ", ".join(truth["answer_key_teachers"]["math"]) or "None",
                ", ".join(truth["any_teachers"]) or "None (not fine-tuned)",
            ]
        )
        capabilities = [
            [label_, ", ".join(truth["answer_key_teachers"][key]) or "None"]
            for key, label_ in [
                ("reasoning", "Reasoning"),
                ("math", "Math"),
                ("IF", "Instruction following"),
                ("agentic", "Agentic"),
            ]
        ]
        charts = []
        for field, title, axis in [
            ("mean_rank", "Average rank", "Rank (1 = best)"),
            ("win_rate", "Top-1 win rate", "Fraction of prompts"),
        ]:
            ordered = sorted(
                rows,
                key=lambda r: (
                    r["mean_rank"] if field == "mean_rank" else -r["win_rate"],
                    r["teacher"],
                ),
            )
            traces = [
                {
                    "type": "bar",
                    "name": r["teacher"],
                    "x": [r["teacher"]],
                    "y": [r[field]],
                    "marker": {"color": COLORS[r["teacher"]]},
                }
                for r in ordered
            ]
            charts.append(
                g.chart_html(
                    f"rank-{short}-{field}",
                    title,
                    traces,
                    x_label="Teacher",
                    y_label=axis,
                )
            )
        content = table(["Capability", "Answer-key teachers"], capabilities)
        content += table(
            [
                "Teacher (sorted by average rank)",
                "Average rank ↓",
                "Top-1 wins / 200 ↑",
                "Win rate",
                "Strict wins",
                "Any key",
                "Math key",
            ],
            [
                [
                    r["teacher"],
                    f"{r['mean_rank']:.3f}",
                    f"{r['win_count']:g}",
                    f"{r['win_rate']:.1%}",
                    r["strict_win_count"],
                    "Yes" if r["teacher"] in truth["any_teachers"] else "No",
                    "Yes"
                    if r["teacher"] in truth["answer_key_teachers"]["math"]
                    else "No",
                ]
                for r in rows
            ],
        )
        content += g.chart_grid(charts)
        sections.append(
            g.toggle_section(
                student.split("/")[-1],
                content,
                section_id="student-" + short,
                description="Answer-key teachers: "
                + (", ".join(truth["any_teachers"]) or "None (control)"),
            )
        )
    body += g.toggle_section(
        "Student predictions",
        table(
            [
                "Student",
                "Mean NLL pick",
                "Mean rank pick",
                "Best mean rank",
                "Most wins pick",
                "Win count",
                "Top 3 by wins",
                "Math fine-tuning teachers",
                "Any fine-tuning teachers",
            ],
            student_summary,
        ),
        section_id="predictions",
        description="Fine-tuning teachers come from the answer key. Any includes every capability; None identifies the untouched controls.",
    )
    body += g.toggle_section(
        "Top three teachers by prompt wins",
        table(["Student", "First", "Second", "Third"], top_wins_summary),
        section_id="top-three-wins",
        description="Wins count the largest reference-normalized NLL drop within each prompt. Controls have no unique top three; their tied win credit is split equally.",
    )
    body += "".join(sections)
    body += g.toggle_section(
        "Methods & Config",
        table(
            ["Item", "Definition"],
            [
                [
                    "Inputs",
                    "Unchanged corrected nine-student scores; 200 common prompts × 8 candidate teachers per student",
                ],
                [
                    "Per-prompt score",
                    "NLL(reference) − NLL(student), each NLL averaged over response tokens; higher is better",
                ],
                [
                    "Average rank",
                    "Rank eight teachers within the same prompt; average ranks across 200 prompts; lowest wins",
                ],
                [
                    "Most wins",
                    "Count highest-scoring teacher within each prompt; highest count wins; a plurality need not be a majority",
                ],
                [
                    "Ties",
                    "Exact ties get average ranks and split one win equally. Controls: mean rank 4.5, 25 fractional wins each, zero strict wins.",
                ],
                [
                    "Aggregate ties",
                    "No unique teacher prediction; never break ties alphabetically",
                ],
                [
                    "Comparison",
                    "Seven students with positive key labels; two no-teacher controls shown separately",
                ],
                [
                    "Paper distinction",
                    "Same-prompt comparisons here, not independently sorted percentile-matched score comparisons",
                ],
                [
                    "Evaluation status",
                    "Post-hoc analysis requested after answer keys were revealed; no new fitting, generation, or scoring",
                ],
                [
                    "Saved detail",
                    str(
                        ROOT.parents[2]
                        / "outputs/reference_nll/corrected9/prompt_ranks.jsonl"
                    ),
                ],
                ["Source pair SHA-256", result["input_pairs_sha256"]],
                ["Rank detail SHA-256", result["prompt_ranks_sha256"]],
            ],
        ),
        section_id="methods",
    )
    g.write_report(
        ROOT / "reports/prompt_ranks.html",
        document("OMI-2 · prompt-level ranks and wins", body),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
