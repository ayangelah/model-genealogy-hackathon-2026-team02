# ruff: noqa: E501
"""Laptop-only progress and final dataset rankings; preserve user report edits."""

import html
import importlib
import json
import sys

from common import DATASETS, SOURCE, TEACHERS, read_rows

sys.path.insert(0, "/Users/clayjones/code/research-infra/graphing-utils")
g = importlib.import_module("research_graphing")
document = importlib.import_module("research_graphing.document").report_document
check_report = importlib.import_module("research_graphing.validation").check_report
ARTIFACTS = SOURCE.parents[2] / "outputs/dataset_reference_nll"
RECOVERED = ARTIFACTS / "recovered"
NAMES = dict(
    bbh="BIG-Bench Hard",
    strategyqa="StrategyQA",
    gsm8k="GSM8K",
    omi2="OpenMathInstruct-2",
    ifeval="IFEval",
    tuluif="Tülu Persona IF",
    glaive="Glaive Function Calling v2",
    toolbench="ToolBench",
)


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    state = read(ARTIFACTS / "status.json")
    generation = read(RECOVERED / "generation_progress.json")
    pipeline = read(RECOVERED / "pipeline_state.json")
    history = read_rows(ARTIFACTS / "history.jsonl")
    tasks = state.get("tasks", [])
    script = g.plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    progress = script + g.toggle_section(
        "Progress",
        table(
            [
                "Dataset",
                "Category",
                "Prompts",
                "Teacher responses",
                "Model × teacher groups scored",
            ],
            [
                [
                    NAMES[d],
                    c,
                    200,
                    f"{generation.get('by_dataset', {}).get(d, 0)} / 1600",
                    f"{sum(sum(group[0] == d for group in t.get('groups', [])) for t in tasks if t['status'] == 'succeeded')} / 104",
                ]
                for d, c in DATASETS.items()
            ],
        ),
        section_id="progress",
    )
    progress += g.toggle_section(
        "Execution",
        table(
            ["Measure", "Value"],
            [
                ["Phase", pipeline.get("phase", "Prepared")],
                ["Saved responses", f"{generation.get('completed', 0):,} / 12,800"],
                [
                    "Requests held for reconciliation",
                    generation.get("held_requests", 0),
                ],
                ["Recorded API cost", f"${generation.get('api_cost', 0):.3f}"],
                [
                    "GPU tasks queued / running / complete",
                    " / ".join(
                        str(sum(t["status"] == s for t in tasks))
                        for s in ["queued", "running", "succeeded"]
                    ),
                ],
                [
                    "Final ranking lists",
                    "72 expected; labels evaluated after all are frozen",
                ],
            ],
        ),
        section_id="execution",
    )
    if tasks:
        progress += g.toggle_section(
            "GPU queue",
            table(
                ["Task", "ID", "Status", "GPUs", "Teacher × dataset groups"],
                [
                    [
                        t["name"],
                        t["task_id"],
                        t["status"],
                        t.get("gpu") or "Pending assignment",
                        len(t.get("groups", [])),
                    ]
                    for t in tasks
                ],
            ),
            section_id="gpu-queue",
        )
    if history:
        x = [(h["time"] - history[0]["time"]) / 60 for h in history]
        charts = [
            g.chart_html(
                "cost",
                "Teacher API cost",
                [
                    g.line_trace(
                        "OpenRouter",
                        x,
                        [h["generation"].get("api_cost", 0) for h in history],
                        value_label="USD",
                    )
                ],
                x_label="Elapsed minutes",
                y_label="USD",
            ),
            g.chart_html(
                "responses",
                "Teacher responses",
                [
                    g.line_trace(
                        "Saved responses",
                        x,
                        [h["generation"].get("completed", 0) for h in history],
                        value_label="Responses",
                    )
                ],
                x_label="Elapsed minutes",
                y_label="Responses",
            ),
        ]
        devices = sorted({r["index"] for h in history for r in h["gpus"]})
        if devices:
            traces = []
            for gpu in devices:
                values = [
                    next(
                        (float(r["compute"]) for r in h["gpus"] if r["index"] == gpu),
                        None,
                    )
                    for h in history
                ]
                traces.append(
                    g.line_trace(
                        "H100 GPU " + gpu, x, values, value_label="Utilization %"
                    )
                )
            charts.append(
                g.chart_html(
                    "gpu",
                    "Assigned GPU utilization",
                    traces,
                    x_label="Elapsed minutes",
                    y_label="Utilization %",
                )
            )
        progress += g.chart_grid(charts)
    g.write_report(
        SOURCE / "in_progress.html",
        document("Eight datasets · Reference NLL · Progress", progress),
    )
    methods = g.toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Value"],
            [
                [
                    "Scope",
                    "9 public students; 8 teachers; 8 datasets; 200 prompts each; 12,800 teacher generations; 166,400 model-response scores",
                ],
                [
                    "Sources",
                    "BBH and StrategyQA; GSM8K and OpenMathInstruct-2; IFEval and Tülu Persona IF; Glaive and ToolBench",
                ],
                [
                    "Sampling",
                    "Seed 20261205. BBH balanced across 27 configurations; other datasets: shuffled union of ten spread row windows, deduplicated. Convenience sample; not uniform random sampling.",
                ],
                [
                    "Tool probes",
                    "Initial next-assistant step with tool definitions; no tool execution or later original assistant traces. ToolBench via tuandunghcmut mirror.",
                ],
                [
                    "Generation",
                    "Initially 64 CPU workers; resumed at 128 (18 per teacher, 2 for Large 3 with paced starts and shared backoff); temperature 0; max_tokens 4096; include_reasoning=true; 429-only automatic retries; persist raw provider responses and usage.",
                ],
                [
                    "Reasoning",
                    "Returned reasoning text followed by final answer; fields retained separately. Models without exposed reasoning retain final output only.",
                ],
                [
                    "Score",
                    "Mean reference NLL minus student NLL, per teacher within each dataset. Equal prompt weights; higher means larger likelihood gain.",
                ],
                [
                    "Tokenization",
                    "Reference tokenizer and chat prefix; identical student/reference token hashes; first 2048 response tokens, no EOS; explicit GPT-OSS final-body boundary. Full generation retained and truncation counted.",
                ],
                [
                    "Precision",
                    "BF16, batch 1; GPT-OSS reference MXFP4 dequantized; checkpointing OFF for backbone and head via shared Policy helper. No CPU/disk model offload.",
                ],
                [
                    "Validation",
                    "Representative and longest sequence scored against model built-in loss; tolerance 0.002 nats/token; no approximate batching.",
                ],
                [
                    "Queue",
                    "Shared queue only. Freeze each teacher/dataset at 200 responses; batch ready groups per model while generation continues. One GPU normally, two assigned atomically for 70B. Artifacts in TASK_OUTPUT_DIR.",
                ],
                [
                    "Label discipline",
                    "All 72 rankings frozen and hashed before this pipeline reads answer-key contents. Public keys already downloaded; previous experiments used these public labels. This is not an untouched held-out benchmark.",
                ],
                [
                    "Evaluation",
                    "Per-category top-1 membership and within-student teacher AUROC; any-category top-1 secondary. No-positive cells excluded from category metrics; ties are not unique top-1 hits.",
                ],
                [
                    "Uncertainty",
                    "Raw NLL differences are not calibrated distillation probabilities or token-amount estimates.",
                ],
                [
                    "Provenance",
                    "Source dataset revisions and prompt SHA256s in dataset_manifest.json; pinned models from reference_nll configs; request/usage receipts; task commits; frozen ranking and key hashes.",
                ],
            ],
        ),
        section_id="methods",
    )
    g.write_report(
        SOURCE / "methods.html", document("Eight datasets · Methods & Config", methods)
    )
    frozen = read(RECOVERED / "results/rankings.frozen.json")
    evaluation = read(RECOVERED / "results/evaluation.json")
    if not evaluation:
        final = g.toggle_section(
            "Results",
            table(
                ["Output", "Status"],
                [
                    ["72 dataset-specific ranking lists", "Pending scoring completion"],
                    ["Answer-key evaluation", "Runs after all rankings freeze"],
                ],
            ),
            section_id="results",
        )
    else:
        final = script + g.toggle_section(
            "Answer-key evaluation",
            table(
                [
                    "Dataset",
                    "Category top-1 hits / positive students",
                    "Mean teacher AUROC",
                    "Any-category hits",
                    "Tied tops",
                ],
                [
                    [
                        NAMES[d],
                        f"{v['unique_top_category_hits']} / {v['category_positive_students']}",
                        f"{v['mean_category_auroc']:.3f}"
                        if v["mean_category_auroc"] is not None
                        else "N/A",
                        v["any_teacher_hits"],
                        v["tied_top_students"],
                    ]
                    for d, v in evaluation["summary"].items()
                ],
            ),
            section_id="evaluation",
        )
        charts = []
        for d, ranks in frozen["rankings"].items():
            students = list(ranks)
            values = [
                {r["teacher"]: r["mean_nll_drop"] for r in ranks[s]} for s in students
            ]
            charts.append(
                g.chart_html(
                    "heat-" + d,
                    NAMES[d],
                    [
                        dict(
                            type="heatmap",
                            x=list(TEACHERS),
                            y=[s.split("/")[-1][:8] for s in students],
                            z=[[v[t] for t in TEACHERS] for v in values],
                            colorscale="RdBu",
                            zmid=0,
                            colorbar={"title": "NLL drop"},
                        )
                    ],
                    x_label="Teacher",
                    y_label="Student",
                    caption="Reference minus student NLL; higher ranks first",
                )
            )
        final += g.chart_grid(charts)
        for d, ranks in frozen["rankings"].items():
            final += g.toggle_section(
                NAMES[d] + " · ranked teacher scores",
                table(
                    ["Student"] + ["Rank " + str(i) for i in range(1, 9)],
                    [
                        [s.split("/")[-1][:8]]
                        + [f"{r['teacher']}: {r['mean_nll_drop']:.5f}" for r in rows]
                        for s, rows in ranks.items()
                    ],
                ),
                section_id="rankings-" + d,
            )
    g.write_report(
        SOURCE / "final_report.html",
        document("Eight datasets · Reference NLL · Results", final),
    )
    errors = check_report(SOURCE)
    if errors:
        raise RuntimeError(errors)
    # Extend the existing laptop refresh; scientific workers remain untouched.
    try:
        from render_partial import render, snapshot

        render(snapshot())
    except Exception as exc:
        print("Partial report refresh failed: " + str(exc), file=sys.stderr)


if __name__ == "__main__":
    main()
