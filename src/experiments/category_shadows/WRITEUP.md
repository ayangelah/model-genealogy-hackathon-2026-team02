# Category shadows

Review snapshot: 2026-12-05 16:34 PST

See in_progress.html for observed test and training status; methods.html for motivation, controls, recipe, and limitations. Task IDs and results are preserved in results/review_summary.json.

The study extends known-teacher shadow training across four categories. Eight feasibility pilots ran, seven passed, and ToolBench failed on its longest input. Scope was reduced by user request to BBH, OMI2, IFEval, and Glaive. The microbatch sweep passed for representative microbatches 1/2/4, but longest examples fit only microbatch 1. Category-specific held-out attribution is not implemented or measured in these scripts.

## Evaluation pipeline

The category evaluation pipeline is now implemented in `score.py`, `pipeline.py`,
`analysis.py`, `evaluate_laptop.py`, and `report.py`. The earlier review snapshot
above predates this implementation.

Run from the repository root with the project environment:

```sh
uv run --locked python src/experiments/category_shadows/evaluate_laptop.py prepare
uv run --locked python src/experiments/category_shadows/evaluate_laptop.py submit
uv run --locked python src/experiments/category_shadows/evaluate_laptop.py watch
uv run --locked python src/experiments/category_shadows/evaluate_laptop.py collect
```

`prepare` freezes available evaluation inputs and produces a dry-run plan on the
server; it does not submit GPU work. `submit` submits currently ready jobs once.
`watch` starts one locked CPU-only server continuation, bounded to 24 hours, which
fills missing retained-dataset training jobs when 80 non-held-out inputs exist,
queues scoring after successful training, and collects complete categories.
Failed tasks remain held; no automatic scientific retries. The continuation uses
only the authoritative shared SQLite queue and pinned code. It never revives
StrategyQA, GSM8K, TuluIF, or ToolBench. `collect` downloads the score bundle, fits
on the laptop, and writes `reports/attribution.html`, marked partial until all
four categories are available. It preserves existing review reports and user edits.

### Methods & Config

Retained datasets: BBH (reasoning), OMI2 (math), IFEval (IF), Glaive (agentic).
Per dataset, the frozen split reserves 20 calibration and 20 test prompts across
all teachers. Each shadow uses 80 available prompts from the remaining 160;
teacher-specific training subsets can differ with generation availability.
No held-out prompt ID can occur in its category's training inputs.

Each category's 8x8 matrix averages base NLL minus shadow NLL, with probe teachers
on rows and shadow teachers on columns. Public targets use the identical paired
base-minus-public NLLs, pinned Gemma-12B tokenizer, response-only mean token loss,
and 2,048-response-token cap. Cached scores require successful-task checksums,
matching model/tokenizer revisions, response hashes, and exact token hashes.
Adapters are hash-pinned; scoring uses BF16 and both activation checkpoints OFF.
Only missing public/base rows are queued; each completed shadow scores 320 rows.

Fit calibration means only. NNLS minimizes squared reconstruction error subject
to nonnegative weights. Sparse fit adds lambda times the sum of weights, with
lambda = 0.01 max(max(A.T b), 0), solved by nonnegative coordinate descent and a
KKT convergence check (including singular matrices). Nearest baseline selects
one column with its optimal nonnegative scalar. Freeze weights before reporting
test RMSE. Coefficients are effective influence, not probabilities or proportions.
The exact-zero target maps to no attribution; no calibrated confidence or
statistical null-detection claim. Single seed and 20 test prompts limit certainty.
Ground-truth labels are loaded only by the laptop report renderer after fitting;
these labels were previously exposed, so this is not a blind discovery study.

Validation: synthetic end-to-end category recovery with independently perturbed
test targets; null and nearest-scale cases; singular sparse KKT conditions;
missing/duplicate coverage, token mismatch, and frozen-input rejection; embedded
remote-script compilation. GPU native-loss validation runs on median and longest
sequences in each scoring task. New adapter inference still requires that runtime
validation; CPU tests alone do not establish GPU compatibility.

## Completed attribution results

All four categories are available in `results/attribution.json` and
`reports/attribution.html`. Sparse fit, NNLS, and nearest baseline agree on all
top predictions: 3 of 8 non-null student/category pairs match a true teacher.
All four null-student category fits have zero weights. Correct non-null cases
are student 378bfb1c on reasoning, math, and agentic; neither student has a
correct top teacher for instruction following. Student d0f25bd6 is incorrect
in all four categories. Fit weights are not calibrated probabilities.
