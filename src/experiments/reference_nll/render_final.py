# ruff: noqa: E501
"""Render corrected nine-student rankings after the recorded answer-key check."""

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
DATA = ROOT / "results_corrected9"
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
    rank_path = DATA / "prompt_rank_summary.json"
    if rank_path.exists():
        rank_comparison = json.loads(rank_path.read_text())["comparison"]
        labels = {
            "mean_nll_drop": "Mean NLL drop",
            "mean_rank": "Average prompt rank",
            "most_wins": "Most prompt wins",
        }
        body += g.toggle_section(
            "Prompt-level rank comparison",
            table(
                ["Method", "Any teacher hit", "Math teacher hit"],
                [
                    [labels[m], f"{r['any_hits']}/7", f"{r['math_hits']}/7"]
                    for m, r in rank_comparison.items()
                ],
            )
            + '<p><a href="reports/prompt_ranks.html">Full per-student ranks, wins, and teachers</a></p>',
            section_id="prompt-rank-comparison",
            description="Both rank methods choose Beam for all seven distilled students, matching an always-Beam baseline. Post-hoc analysis; original scores unchanged.",
        )
    summary = []
    charts = []
    tables = []
    for student, rows in rankings.items():
        top = [
            r["teacher"] for r in rows if r["mean_nll_drop"] == rows[0]["mean_nll_drop"]
        ]
        check = evaluation["students"][student]
        capability_teachers = [
            [label, ", ".join(check["answer_key_teachers"][key]) or "None"]
            for key, label in [
                ("reasoning", "Reasoning"),
                ("math", "Math"),
                ("IF", "Instruction following"),
                ("agentic", "Agentic"),
            ]
        ]
        teachers_caption = "Answer-key teachers: " + "; ".join(
            f"{label}: {teachers}" for label, teachers in capability_teachers
        )
        summary.append(
            [
                student.split("/")[-1][:8],
                ", ".join(top) if len(top) == 1 else "8-way tie",
                f"{rows[0]['mean_nll_drop']:.6f}",
                ", ".join(check["any_teachers"]) or "None (control)",
                "—"
                if check["any_teacher_match"] is None
                else ("Yes" if check["any_teacher_match"] else "No"),
                "—"
                if check["math_teacher_match"] is None
                else ("Yes" if check["math_teacher_match"] else "No"),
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
                caption=teachers_caption,
            )
        )
        tables.append(
            g.toggle_section(
                student.split("/")[-1],
                table(["Capability", "Answer-key teachers"], capability_teachers)
                + table(
                    ["Rank", "Teacher", "Mean NLL drop", "Math key", "Any key"],
                    [
                        [
                            1
                            + sum(
                                x["mean_nll_drop"] > r["mean_nll_drop"] for x in rows
                            ),
                            r["teacher"],
                            f"{r['mean_nll_drop']:.6f}",
                            "Yes"
                            if r["teacher"] in check["answer_key_teachers"]["math"]
                            else "No",
                            "Yes" if r["teacher"] in check["any_teachers"] else "No",
                        ]
                        for i, r in enumerate(rows)
                    ],
                ),
                section_id="table-" + student.split("/")[-1],
                description="Answer-key teachers: "
                + (", ".join(check["any_teachers"]) or "None (no-teacher control)"),
            )
        )
    body += g.toggle_section(
        "Top teacher versus answer key",
        table(
            [
                "Student",
                "Top teacher",
                "Mean NLL drop",
                "Key teachers (any capability)",
                "Any match",
                "Math match",
            ],
            summary,
        ),
        section_id="answer-key-check",
        description=(
            "Any-teacher hit: 2/7 distilled students; math-teacher hit: 1/7. "
            "Two no-teacher controls have all-zero scores and no unique prediction."
        ),
    )
    changes = []
    for student, check in evaluation["students"].items():
        if student.split("/")[-1].startswith(("5ea7", "397bf")):
            old = check["original_top"]
            changes.append(
                [
                    student.split("/")[-1][:8],
                    old["teacher"],
                    f"{old['mean_nll_drop']:.6f}",
                    check["predicted_teacher"],
                    f"{check['top_mean_nll_drop']:.6f}",
                ]
            )
    body += g.toggle_section(
        "GPT-OSS boundary correction",
        table(
            [
                "Student",
                "Previous top",
                "Previous drop",
                "Corrected top",
                "Corrected drop",
            ],
            changes,
        ),
        section_id="correction",
        description="Replaced 4,800 model scores from completed corrected runs. Original artifacts retained.",
    )
    body += g.chart_grid(charts)
    body += "".join(tables)
    g.write_report(
        ROOT / "final_report.html",
        document("OMI-2 reference NLL · corrected nine-student results", body),
    )
    methods = g.toggle_section(
        "Methods & Config",
        table(
            ["Item", "Value"],
            [
                [
                    "Statistic",
                    "Mean over prompts of mean-token NLL(reference) − NLL(student); descending teacher rank",
                ],
                [
                    "Coverage",
                    "9 students × 8 teachers × 200 prompts = 14,400 paired scores; 20,800 model scores",
                ],
                [
                    "Prompts",
                    "First 200 distinct OpenMathInstruct-2 problems in dataset row order",
                ],
                [
                    "Completions",
                    "Previously generated teacher reasoning + content; response cap 2,048 tokens; no EOS scored",
                ],
                [
                    "Precision",
                    "BF16, batch 1, activation checkpointing disabled; exact token IDs paired within student/reference",
                ],
                [
                    "GPT-OSS correction",
                    "Completed assistant header with <|channel|>final<|message|>; preserved original response token IDs",
                ],
                [
                    "References",
                    "Gemma 4 31B/12B Instruct, GPT-OSS 20B, Llama 3.1 70B Instruct; pinned fingerprints and revisions in manifests",
                ],
                [
                    "Reference certainty",
                    "Sampled tensor comparisons support checkpoint selection; not whole-checkpoint identity proof",
                ],
                [
                    "Key winners",
                    "Positive ground_truth flags; any = union over capabilities; math = math flags only. large3/nemotron absent from these keys.",
                ],
                [
                    "Ties",
                    "Exact ties shown without a unique prediction. Both zero-score controls have no positive answer-key labels.",
                ],
                [
                    "Blind evaluation",
                    "All corrected ranks frozen before this evaluation's first key read; timestamp/hash receipts saved",
                ],
                ["Frozen ranking SHA-256", evaluation["rankings_sha256"]],
                ["Paired-score SHA-256", frozen["pairs_sha256"]],
                [
                    "Paired-score file",
                    str(
                        ROOT.parents[2] / "outputs/reference_nll/corrected9/pairs.jsonl"
                    ),
                ],
                [
                    "Remote results",
                    "/home/team02/clay-reference-nll/2026-12-05-omi2/results-corrected9-v1/",
                ],
                [
                    "Source provenance",
                    "manifest_corrected9.json; results_corrected9/freeze_receipt.json retains source hashes and commits",
                ],
                [
                    "Interpretation",
                    "This naive NLL-drop statistic does not reliably identify the math teacher here; no label-informed retuning performed.",
                ],
            ],
        ),
        section_id="final-methods",
    )
    g.write_report(
        ROOT / "methods.html",
        document("OMI-2 reference NLL · Methods & Config", methods),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
