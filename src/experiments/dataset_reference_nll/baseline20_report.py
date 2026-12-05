# ruff: noqa: E501
"""Read-only 20-point baseline report; no answer-key access."""

from common import DATASETS, SOURCE, TEACHERS, atomic, model_configs
from laptop import ARTIFACTS, call, connection
from render_report import NAMES, check_report, document, g, table


def main():
    import json

    snapshot = json.loads((ARTIFACTS / "baseline20_snapshot.json").read_text())
    payload = dict(
        root="/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-20-v1",
        configs=model_configs(),
        teachers=list(TEACHERS),
        prompts=snapshot["files"]["selection.json"]["prompts"],
    )
    with connection() as (ssh, env, _):
        state = call(ssh, env, (SOURCE / "collect_partial.py").read_text(), payload)
    atomic(ARTIFACTS / "baseline20_partial.json", state)
    cells = state["cells"]
    students = sorted({c["student"] for c in cells})
    lookup = {(c["dataset"], c["student"], c["teacher"]): c for c in cells}
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    body += g.toggle_section(
        "Coverage",
        table(
            ["Measure", "Value"],
            [
                ["Snapshot", g.local_time(state["time"], "America/Los_Angeles")],
                [
                    "Complete teacher × student × dataset cells",
                    f"{sum(c['complete'] for c in cells)} / 576",
                ],
                [
                    "Matched response pairs",
                    f"{sum(c['paired'] for c in cells)} / 11,520",
                ],
                ["Answer-key evaluation", "Pending all 72 frozen rankings"],
            ],
        ),
        section_id="coverage",
    )
    charts = []
    summary = []
    for d in DATASETS:
        rows = []
        for s in students:
            ready = sorted(
                [lookup[d, s, t] for t in TEACHERS if lookup[d, s, t]["complete"]],
                key=lambda c: -c["mean_nll_drop"],
            )
            rows.append(
                [s[:8]]
                + [
                    f"{lookup[d, s, t]['mean_nll_drop']:+.4f}"
                    if lookup[d, s, t]["complete"]
                    else "Pending"
                    for t in TEACHERS
                ]
            )
            if len(ready) >= 2:
                best = ready[0]["mean_nll_drop"]
                leaders = [
                    c["teacher"]
                    for c in ready
                    if abs(c["mean_nll_drop"] - best) <= 1e-8
                ]
                summary.append(
                    dict(
                        dataset=d,
                        student=s[:8],
                        leaders=leaders,
                        score=best,
                        coverage=len(ready),
                    )
                )
        charts.append(
            g.chart_html(
                "baseline20-" + d,
                NAMES[d],
                [
                    dict(
                        type="heatmap",
                        x=list(TEACHERS),
                        y=[s[:8] for s in students],
                        z=[
                            [
                                lookup[d, s, t]["mean_nll_drop"]
                                if lookup[d, s, t]["complete"]
                                else None
                                for t in TEACHERS
                            ]
                            for s in students
                        ],
                        colorscale="RdBu",
                        zmid=0,
                    )
                ],
                x_label="Teacher",
                y_label="Student",
                height=350,
                caption="20 matched prompts per colored cell; blank means pending.",
            )
        )
        body += g.toggle_section(
            NAMES[d],
            table(["Student"] + list(TEACHERS), rows),
            section_id="scores-" + d,
        )
    body += g.chart_grid(charts)
    body += g.toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Value"],
            [
                [
                    "Metric",
                    "Mean reference NLL minus student NLL; higher is greater likelihood gain.",
                ],
                [
                    "Sampling",
                    "20 shared prompts per dataset with all teacher responses available; availability-biased subset.",
                ],
                [
                    "Comparisons",
                    "Only complete 20-response cells shown. Missing teachers can change the leading teacher.",
                ],
                [
                    "Reasoning",
                    "Original saved reasoning followed by final text; first 2048 response tokens scored.",
                ],
                ["Labels", "No answer keys opened by this report."],
                ["Refresh", "Read-only snapshot; no automatic refresh promised."],
            ],
        ),
        section_id="methods",
    )
    g.write_report(
        SOURCE / "reports/baseline20_results.html",
        document("20-point baseline · provisional results", body),
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError(errors)
    print(
        json.dumps(
            dict(
                complete_cells=sum(c["complete"] for c in cells),
                pairs=sum(c["paired"] for c in cells),
                summary=summary,
            )
        )
    )


if __name__ == "__main__":
    main()
