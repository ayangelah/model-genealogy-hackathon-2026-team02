"""Local rendering of measured CUDA kernel dispatch."""

import json
from pathlib import Path

from render_report import (
    check_report,
    report_document,
    table,
    toggle_section,
    write_report,
)

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "kernel_audit_results.json").read_text())
    rows = []
    for result in data["results"]:
        for case in result["cases"]:
            operators = {r["name"]: r["count"] for r in case["operators"]}
            names = [r["name"] for r in case["cuda_kernels"]]
            fused = [n for n in names if "flash_fprop" in n or "fmha_cutlass" in n]
            rows.append(
                [
                    result["model"]["repo"].split("/")[-1],
                    case["name"],
                    operators.get("aten::_scaled_dot_product_cudnn_attention", 0),
                    operators.get("aten::_scaled_dot_product_efficient_attention", 0),
                    "cuDNN Flash + CUTLASS fused"
                    if fused
                    else "Eager; separate softmax and GEMM",
                ]
            )
    body = toggle_section(
        "Verified dispatch",
        table(
            [
                "Model",
                "Scoring path",
                "cuDNN attention calls",
                "CUTLASS attention calls",
                "Observed kernels",
            ],
            rows,
        ),
        section_id="dispatch",
    )
    body += toggle_section(
        "Methods & Config",
        table(
            ["Setting", "Observed"],
            [
                [
                    "Evidence",
                    "CUDA profiler events and saved Chrome traces; actual kernel names",
                ],
                [
                    "Inputs",
                    "Median/longest production inputs; batch-2 longest pilot inputs",
                ],
                [
                    "Execution",
                    "Three parallel H100 queue tasks; warmup before profiling; BF16",
                ],
                [
                    "Scoring changes",
                    "None; original nll() and pilot batch_nll() profiled",
                ],
                ["Provenance", data["results"][0]["commit"]],
                [
                    "Raw traces",
                    "/home/team02/clay-reference-nll/2026-12-05-omi2/kernel_audit/",
                ],
                [
                    "Result scope",
                    "Tested references and input shapes only; main scoring paused",
                ],
            ],
        ),
        section_id="kernel-methods",
    )
    write_report(
        ROOT / "reports/kernel_audit.html",
        report_document("Reference scoring kernel audit", body),
    )
    errors = check_report(ROOT)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
