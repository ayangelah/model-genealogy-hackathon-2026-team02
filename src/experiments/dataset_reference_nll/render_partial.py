# ruff: noqa: E501
"""Laptop-only live partial results, invoked by the existing report refresh."""

import argparse
import html
import importlib
import json

from common import DATASETS, SOURCE, TEACHERS, atomic, model_configs, read_rows
from laptop import ARTIFACTS, REMOTE, call, connection
from render_report import NAMES, check_report, document, g, table

Charts = importlib.import_module("research_graphing.validation").Charts


def snapshot():
    payload = dict(
        root=REMOTE,
        configs=model_configs(),
        teachers=list(TEACHERS),
        prompts={
            d: [
                r["prompt_id"] for r in read_rows(ARTIFACTS / "probes" / (d + ".jsonl"))
            ]
            for d in DATASETS
        },
    )
    with connection() as (ssh, env, _):
        state = call(ssh, env, (SOURCE / "collect_partial.py").read_text(), payload)
    atomic(ARTIFACTS / "partial_scores.json", state)
    return state


def render(state):
    cells = state["cells"]
    students = sorted({c["student"] for c in cells})
    lookup = {(c["dataset"], c["student"], c["teacher"]): c for c in cells}
    body = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    body += g.toggle_section(
        "Partial results",
        table(
            ["Measure", "Value"],
            [
                ["Snapshot", g.local_time(state["time"], "America/Los_Angeles")],
                [
                    "Complete teacher score cells",
                    f"{sum(c['complete'] for c in cells)} / 576",
                ],
                [
                    "Matched response pairs",
                    f"{sum(c['paired'] for c in cells):,} / 115,200",
                ],
                [
                    "Status",
                    "Provisional; answer-key evaluation remains reserved for final results",
                ],
                [
                    "Refresh",
                    "Existing laptop watcher, approximately every 30–60 seconds",
                ],
            ],
        ),
        section_id="partial-status",
    )
    for label, datasets, section in (
        (
            "By student · reasoning and math",
            ["bbh", "strategyqa", "gsm8k", "omi2"],
            "student-reasoning-math",
        ),
        (
            "By student · instruction following and agentic",
            ["ifeval", "tuluif", "glaive", "toolbench"],
            "student-if-agentic",
        ),
    ):
        rows = []
        for student in students:
            values = []
            for dataset in datasets:
                ready = [
                    lookup[dataset, student, teacher]
                    for teacher in TEACHERS
                    if lookup[dataset, student, teacher]["complete"]
                ]
                coverage = f"{len(ready)}/8 teachers"
                if len(ready) < 2:
                    values.append(f"Pending · {coverage}")
                    continue
                best = max(c["mean_nll_drop"] for c in ready)
                leaders = [
                    c["teacher"]
                    for c in ready
                    if abs(c["mean_nll_drop"] - best) <= 1e-8
                ]
                values.append(f"{' = '.join(leaders)} · {best:+.3f} · {coverage}")
            rows.append([student[:8]] + values)
        body += g.toggle_section(
            label,
            "<p>Leading teacher · NLL drop · complete teacher coverage. Leaders compare only available teachers; ties are shown explicitly.</p>"
            + '<div style="overflow-x:auto">'
            + table(["Student"] + [NAMES[d] for d in datasets], rows)
            + "</div>",
            section_id=section,
        )
    charts = []
    for dataset in DATASETS:
        charts.append(
            g.chart_html(
                "partial-" + dataset,
                NAMES[dataset],
                [
                    dict(
                        type="heatmap",
                        x=list(TEACHERS),
                        y=[s[:8] for s in students],
                        z=[
                            [
                                lookup[dataset, s, t]["mean_nll_drop"]
                                if lookup[dataset, s, t]["complete"]
                                else None
                                for t in TEACHERS
                            ]
                            for s in students
                        ],
                        colorscale="RdBu",
                        zmid=0,
                        colorbar={"title": "NLL drop"},
                        hovertemplate="Student %{y}<br>Teacher %{x}<br>NLL drop %{z:.5f}<br>200 matched prompts<extra></extra>",
                    )
                ],
                x_label="Teacher",
                y_label="Student",
                height=360,
                caption="Complete 200-prompt cells only. Blank means incomplete, not zero. Higher is better.",
            )
        )
    body += g.chart_grid(charts)
    for dataset in DATASETS:
        rows = []
        for student in students:
            available = [lookup[dataset, student, t] for t in TEACHERS]
            ranked = sorted(
                [c for c in available if c["complete"]],
                key=lambda c: -c["mean_nll_drop"],
            )
            ranking = "Awaiting ≥2 complete teachers"
            if len(ranked) >= 2:
                ranking = ranked[0]["teacher"]
                for previous, current in zip(ranked, ranked[1:]):
                    separator = (
                        " = "
                        if abs(previous["mean_nll_drop"] - current["mean_nll_drop"])
                        <= 1e-8
                        else " > "
                    )
                    ranking += separator + current["teacher"]
            values = []
            for c in available:
                n = c["paired"]
                if n:
                    values.append(
                        f"{c['mean_nll_drop']:+.5f} ({n}/200)"
                        + ("*" if n < 200 else "")
                    )
                else:
                    values.append(
                        f"— (student {c['student_scored']}; ref {c['reference_scored']})"
                    )
            rows.append([student[:8], ranking] + values)
        body += g.toggle_section(
            NAMES[dataset] + " · scores and available-teacher ranking",
            '<div style="overflow-x:auto">'
            + table(["Student", "Order among complete teachers"] + list(TEACHERS), rows)
            + "</div>",
            section_id="partial-table-" + dataset,
        )
    body += g.toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Definition"],
            [
                [
                    "Score",
                    "Mean(reference NLL − student NLL), paired by identical prompt, response and token hashes.",
                ],
                [
                    "Partial cells (*)",
                    "Provisional mean over currently paired responses. Workers score by length; partial samples are biased toward shorter sequences and are excluded from rankings and heatmaps.",
                ],
                [
                    "Ranking scope",
                    "Only teachers with all 200 paired prompts for that student/dataset. Missing teachers may change the order. Equal values are ties; table order is not a tie-break result.",
                ],
                [
                    "Sources",
                    "Read-only snapshots of running/succeeded shared-queue task artifacts. Failed-task scores excluded; duplicate identities and mismatched pairs rejected.",
                ],
                [
                    "Refresh",
                    "Uses the existing laptop report watcher. Last successful snapshot remains visible during connection failures or laptop sleep; consult its timestamp.",
                ],
                [
                    "Answer keys",
                    "No answer-key files read. Final ranking freeze and answer-key evaluation are unchanged.",
                ],
            ],
        ),
        section_id="partial-methods",
    )
    body += g.toggle_section(
        "Student IDs",
        table(["Display", "Full student ID"], [[s[:8], s] for s in students]),
        section_id="partial-students",
    )
    # Stable report name and shared writer preserve user-authored text overlays.
    page = document("Eight datasets · Live partial teacher scores", body)
    marker = f'<meta name="partial-snapshot" content="{state["time"]}">'
    # Artifact CSP forbids fetch; reload the same report without network scripting.
    refresh = """<script>
setInterval(() => {
  if (!document.hidden && location.protocol !== 'file:') location.reload();
}, 60000);
</script>"""
    page = page.replace("</head>", marker + "</head>")
    page = page.replace("</body>", refresh + "</body>")
    report = SOURCE / "reports/partial_results.html"
    report.parent.mkdir(exist_ok=True)
    g.write_report(report, page)
    errors = check_report(SOURCE)
    parser = Charts()
    parser.feed(report.read_text())
    errors.extend(parser.errors)
    if errors:
        raise RuntimeError(html.escape(str(errors)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    state = (
        json.loads((ARTIFACTS / "partial_scores.json").read_text())
        if args.cached
        else snapshot()
    )
    render(state)
    print(
        json.dumps(
            dict(
                complete_cells=sum(c["complete"] for c in state["cells"]),
                paired=sum(c["paired"] for c in state["cells"]),
            )
        )
    )


if __name__ == "__main__":
    main()
