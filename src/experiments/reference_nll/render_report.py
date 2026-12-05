# ruff: noqa: E501
"""Laptop-only progress report; never reads answer keys."""

import html
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/clayjones/code/research-infra/graphing-utils")
graphing = importlib.import_module("research_graphing")
chart_grid = graphing.chart_grid
chart_html = graphing.chart_html
line_trace = graphing.line_trace
plotly_script = graphing.plotly_script
toggle_section = graphing.toggle_section
write_report = graphing.write_report
report_document = importlib.import_module("research_graphing.document").report_document
check_report = importlib.import_module("research_graphing.validation").check_report

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT.parents[2] / "outputs/reference_nll"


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


def main():
    responses = [
        json.loads(line)
        for line in (ARTIFACTS / "responses.jsonl").read_text().splitlines()
    ]
    cost = []
    total = 0
    for r in responses:
        total += r["usage"]["cost"]
        cost.append(total)
    evidence = [
        json.loads(line)
        for line in (ROOT / "reference_evidence.jsonl").read_text().splitlines()
    ]
    progress_path = ARTIFACTS / "remote_progress.json"
    progress = (
        json.loads(progress_path.read_text()).get("progress", {})
        if progress_path.exists()
        else {}
    )
    scored = sum(progress.get("scores", {}).values())
    refrows = []
    for e in evidence:
        if "tensors" not in e or not (
            e["reference"].endswith("-it") or "gpt-oss" in e["reference"]
        ):
            continue
        vals = [r["relative_l2"] for r in e["tensors"] if "q_proj" in r["tensor"]]
        refrows.append(
            [
                e["student"].split("/")[-1][:8],
                e["reference"],
                f"{min(vals):.5f}–{max(vals):.5f}",
            ]
        )
    body = plotly_script(
        "/Users/clayjones/.cache/research-infra/assets/plotly-3.1.0.min.js"
    )
    body += toggle_section(
        "Progress",
        table(
            ["Measure", "Observed"],
            [
                ["Teacher responses", f"{len(responses)} / 1,600"],
                ["Recorded API cost", f"${total:.3f}"],
                [
                    "Interrupted-call accounting",
                    "Three unresolved requests; conservative reserve retained",
                ],
                ["Students", "8 active; Llama deferred"],
                [
                    "Scoring",
                    f"{scored:,} / 17,600 model-response likelihoods; loss checks passed",
                ],
                ["Teacher rankings", "Pending complete paired scores"],
                ["Answer keys", "Unopened"],
            ],
        ),
        section_id="progress",
    )
    body += chart_grid(
        [
            chart_html(
                "api-cost",
                "Teacher generation cost",
                [
                    line_trace(
                        "OpenRouter",
                        list(range(1, len(cost) + 1)),
                        cost,
                        value_label="USD",
                    )
                ],
                x_label="Saved responses",
                y_label="USD",
                summary="Estimated full generation: ~$13",
            ),
            chart_html(
                "generation",
                "Saved responses",
                [
                    line_trace(
                        "Responses",
                        list(range(1, len(cost) + 1)),
                        list(range(1, len(cost) + 1)),
                        value_label="Responses",
                    )
                ],
                x_label="Completed request",
                y_label="Saved responses",
            ),
        ]
    )
    body += toggle_section(
        "Reference weight evidence",
        table(
            ["Student prefix", "Selected reference", "Q-projection relative L2 range"],
            refrows,
        ),
        section_id="references",
        description="Samples from early, middle and late layers; exact sampled equality is not proof of whole-checkpoint identity.",
    )
    write_report(
        ROOT / "in_progress.html",
        report_document("OMI-2 reference NLL · in progress", body),
    )
    methods = toggle_section(
        "Methods & Config",
        table(
            ["Item", "Setting"],
            [
                [
                    "Method",
                    "arXiv:2607.09692 §3.1; mean completion NLL(reference) − NLL(student)",
                ],
                [
                    "Scope",
                    "Eight public non-Llama students, eight candidate teachers; no calibration or threshold tuning",
                ],
                [
                    "Prompts",
                    "First 200 unique problem strings from OpenMathInstruct-2 train, in dataset row order; fixed before scoring",
                ],
                [
                    "Sampling limitation",
                    "Convenience sample, not a random estimate of the entire OMI-2 distribution",
                ],
                [
                    "Generation",
                    "OpenRouter; one response per teacher/prompt; temperature 0; max_tokens 4096; default reasoning; 32 concurrent CPU requests on server",
                ],
                [
                    "Response serialization",
                    "Returned reasoning text, then newline, then content; original channel fields preserved in raw receipts",
                ],
                [
                    "Likelihood",
                    "Reference chat generation prefix; response-only labels; no EOS suffix; first 2048 response tokens per model family",
                ],
                [
                    "Pairing",
                    "Identical prefix and response IDs for student/reference; tokenizer pinned to reference",
                ],
                [
                    "Precision",
                    "BF16; GPT-OSS reference MXFP4 weights dequantized; no activation checkpointing",
                ],
                [
                    "Aggregation",
                    "Equal-weight mean across prompts for each teacher/student; descending NLL drop",
                ],
                [
                    "Ties",
                    "Report all exact maxima; no evidence-based unique winner when scores tie",
                ],
                [
                    "Blindness",
                    "No answer keys or previous teacher-attribution outputs read before frozen ranking artifact",
                ],
                [
                    "Final evaluation",
                    "After freezing all eight rankings: report top teacher membership among any positive teacher, and math-positive teachers separately",
                ],
                [
                    "Artifacts",
                    "Prompts, raw responses, usage receipts, token IDs, token NLLs, model revisions, paired NLLs, source hashes retained",
                ],
                [
                    "Reference evidence",
                    "Pinned safetensor samples across embeddings, norms, attention and MLP; compare Gemma base versus instruct",
                ],
                [
                    "API interruption",
                    "One serial request and two migration requests interrupted; unknown charges conservatively reserved; completed responses reused",
                ],
                [
                    "Execution",
                    "Finish all teacher generation before shared-queue GPU scoring; committed scripts and source hashes retained",
                ],
            ],
        ),
        section_id="methods-config",
    )
    write_report(
        ROOT / "methods.html",
        report_document("OMI-2 reference NLL · Methods & Config", methods),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
