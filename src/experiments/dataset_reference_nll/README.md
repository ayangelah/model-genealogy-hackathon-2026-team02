# Dataset reference-NLL experiment: agent handoff

This is the current entry point. `WRITEUP.md` contains chronological method notes;
its earlier descriptions of 200 prompts, category averaging, and probability
thresholding are superseded below.

## Status at handoff (2026-12-05)

| Workstream | Verified status |
| --- | --- |
| Original 200-prompt experiment | User explicitly requested generation completion on 2026-12-05: all eight original datasets × 200 prompts × eight teachers. Generation-only resume running at commit `c136f861727aeee5cb976433047e7cb674df7ebb`; inspect `generation_resume_launch.json`, `generation_progress.json`, and `generation_resume_finished.json` in the original run root. Existing 10,344 responses retained; missing pairs retried with authorization receipts. |
| Public 20-prompt baseline | Complete: 13/13 GPU tasks succeeded; nine students, four references, 72 dataset rankings, 11,520 paired student/reference responses. Server freeze receipt and answer-key evaluation exist. |
| Public probability reports | Complete and published to main: pooled Dirichlet and separate pooled NLL-softmax reports. |
| Private 20-prompt extension | Separate ongoing workstream: 30 succeeded, four running at this snapshot. Inspect live queue before acting; do not restart or cancel it. |

The public baseline's frozen ranking SHA256 is
`25f26fcc45caf2734da85c5cef4f7922a9996a61acd7d649ed4e4f47434e98c7`.
The private extension is not included in the public Brier scores below.

## Reports and results

All paths in this table are relative to this directory.

| Artifact | Purpose |
| --- | --- |
| `reports/nll_softmax.html` | Latest requested report: continuous NLL differences → softmax probabilities; errors by student and category, teacher annotations, probability tables, raw pooled improvements, heatmaps. |
| `results/nll_softmax.json` | Machine-readable pooled NLL improvements, probabilities, binary targets, Brier scores, and provenance hashes. |
| `reports/dirichlet_alpha2.html` | Separate count-based report, same presentation; pooled outright-win counts with α=2, **no cutoff**. |
| `results/dirichlet_alpha2.json` | Count vectors, posterior parameters, probabilities, targets, Brier scores, provenance. |
| `reports/baseline20_results.html` | Per-student, per-dataset teacher tables; sorted by outright wins descending, NLL improvement breaks ties. Includes original NLL rank, raw student NLL, and tied wins. |
| `reports/partial_results.html`, `in_progress.html` | Historical/streaming 200-point views; may still refresh from old watchers. They are not the authoritative completed 20-point probability reports. |
| `dataset_manifest.json` | Dataset source provenance and original prompt sampling. |

Local report browser:
`http://127.0.0.1:8766/experiments/dataset_reference_nll/reports`

Latest report:
`http://127.0.0.1:8766/artifact/dataset_reference_nll/reports/nll_softmax.html`

The browser is laptop-local. To discover/reuse it, run from
`/Users/clayjones/code/research-infra/experiment-browser`:

```sh
python3 -m expweb --repo /Users/clayjones/code/model-genealogy-hackathon-2026-team02 status
```

## Inputs and scientific method

| Category | Datasets |
| --- | --- |
| reasoning | BIG-Bench Hard (`bbh`), StrategyQA (`strategyqa`) |
| math | GSM8K (`gsm8k`), OpenMathInstruct-2 (`omi2`) |
| IF | IFEval (`ifeval`), Tülu Persona IF (`tuluif`) |
| agentic | Glaive Function Calling v2 (`glaive`), ToolBench (`toolbench`) |

Eight teacher keys: `large`, `beam`, `inkling`, `muse`, `ergo`, `maverick`,
`large3`, `nemotron`. The 20-point baseline reuses 20 prompt IDs per dataset with
responses available from all teachers: 1,280 frozen teacher responses. Selection
was availability-biased, not a uniform sample. See server `selection.json`.

Generation preserves exposed reasoning followed by final content. Reasoning is
included only where returned; absence is not synthesized. Generation used
max_tokens=4096 and temperature=0. Scoring uses the first 2,048 completion tokens,
equal prompt weights, BF16, batch 1, no CPU/disk model offload, and both backbone
and output-head activation checkpointing disabled. The explicit GPT-OSS assistant
final-body boundary correction is retained.

For each teacher response, score the student and its matching reference using
identical tokenizer/prompt/response token IDs. The measurement is
`Δ = reference completion NLL − student completion NLL` (nats/token).
Positive Δ means the student assigns greater likelihood to that teacher response.
Pair hashes and representative/longest built-in loss agreement are checked.

Pinned public model/reference configurations are loaded by `common.model_configs()`
from sibling `reference_nll/configs/` and `reference_nll/llama_configs/`.
`win_counts.py` checks pair identity and calculates both NLL means and prompt wins.
An outright win is a unique largest Δ among all eight teachers on one prompt;
values within 1e-8 tie. All report cells now have complete 20-prompt coverage.

## Current probability estimates and evaluation

Both current reports pool the two datasets within each category: 40 equally
weighted prompts per student/category. There are nine students × four categories
× eight teachers = **288 binary predictions**.

**Dirichlet:** sum the two datasets' outright-win counts teacher by teacher, apply
one symmetric prior `Dirichlet(2,…,2)`, and use `(wins_t + 2)/(sum(wins) + 16)`.
Tied prompts do not contribute outright counts; zero-win cells remain uniform.
The user removed the 0.1 cutoff. Do not restore it or average dataset posteriors.

**NLL softmax (latest report):** average Δ over all 40 prompts, then compute
`p_t = exp(mean_Δ_t/T) / sum_j exp(mean_Δ_j/T)` with fixed **T=1 nat/token**.
Use stable softmax. No rank counts, Dirichlet update, cutoff, or label fitting.
This normalizes geometric-mean per-token likelihood ratios. Do not sum mean NLLs
or multiply by prompt count to sharpen probabilities without a new method decision.

These are relative weights that sum to one, not calibrated independent
teacher-inclusion probabilities. Answer keys can contain zero or multiple teachers;
that mismatch is explicitly disclosed in Methods & Config.

Brier target is `ground_truth[category][teacher] > 0`. Do not use the raw amount as
a binary target, normalize multi-positive targets, or drop no-teacher cases.
Brier is the **mean** squared error across all 288 entries. Each student has 32
entries. Student error share is its squared-error sum divided by the overall sum.
There are 11 no-teacher category cells and two multi-teacher cells.

| Method | Overall Brier (lower better) |
| --- | ---: |
| Uniform 1/8 | 0.085937500 |
| Pooled outright wins, Dirichlet α=2, no cutoff | 0.084768282 |
| Pooled mean NLL improvements, softmax T=1 | 0.082206234 |

Historical results: averaging dataset-level Dirichlet means scored 0.082100909;
thresholding pooled Dirichlet probabilities below 0.1 scored 0.086597399. These
are superseded variants, not current report settings. The previously quoted 28%
top-1 accuracy was for the earlier averaged-Dirichlet variant, not necessarily
for either current report; recompute from current JSON before quoting accuracy.

Public answer keys were shown at the user's explicit request before all Llama
scores completed. Do not describe these reports as untouched held-out evaluation
or claim that no labels were seen before all rankings. Label annotations do not
enter the probability calculation; neither α nor T was optimized on these labels.

## Reproduce on the laptop

From the repository root, with the existing local artifacts:

```sh
uv run --locked python src/experiments/dataset_reference_nll/baseline20_report.py
uv run --locked python src/experiments/dataset_reference_nll/dirichlet_scores.py
uv run --locked python src/experiments/dataset_reference_nll/nll_softmax.py
uv run --locked python -m unittest discover -s src/experiments/dataset_reference_nll -p 'test_*.py'
```

`baseline20_report.py` reads local `outputs/dataset_reference_nll/`:

- `baseline20_snapshot.json`: task IDs/configs/status, scores, and `selection.json`.
- `baseline20_final_labels.json`: public answer keys and label-reveal metadata.
- It writes `baseline20_student_rankings.json`, consumed by both probability reports.

These local raw input artifacts are **not Git-tracked**. A fresh clone can view the
committed reports/results but needs those artifacts recovered before recomputing.
Preserve their full precision. The probability JSONs include input SHA256 hashes.

For recovery, use `laptop.connection()` and `laptop.call()` for authenticated
read-only SSH; they read local `.env` without exposing secrets. Select tasks from
the server queue by the exact public baseline `config.experiment_root` below.
Read each task's `output_dir/scores.jsonl` and verify against `result.json`'s
`scores_sha256`. Assemble the snapshot using the existing local schema and server
`selection.json`; public keys are under that run's `answer_keys/henryac/<student>/`.
Do not rerun GPU scoring merely because laptop snapshots are missing.

Report generation must stay on the laptop, use `g.write_report` and
`g.toggle_section`, and preserve user-owned `report_text_edits.json`. The renderers
run the shared report validator. Keep scientific/configuration explanations in
Methods & Config; preserve the student-first format and per-student error headings.

## Server artifacts and execution

| Location | Contents |
| --- | --- |
| `/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-v1` | Original 200-point run; cancellation receipt, raw generations, request/billing records, held requests and historical streaming artifacts. |
| `/home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-20-v1` | Completed public baseline; frozen input selection, queue receipts, public keys, `complete.json`, `results/rankings.frozen.json`, `results/freeze_receipt.json`, `results/evaluation.json`. |
| `/home/team02/clay-dataset-reference-nll/2026-12-05-private-20-v1` | Separate private extension. Inspect `pipeline_state.json`, `rankings.json`, and `finished.json` if present. |
| `/home/team02/model-genealogy/outputs/<task-id>` | Durable per-task scores, validation, configs, logs, and pinned-source metadata. |
| `/home/team02/model-genealogy/task_queue.sqlite3` | Shared authoritative GPU task state. Always pass explicitly. |

Use actual task configs/receipts for execution SHAs. Later report commits are not
the scientific execution commit. Do not relabel cancelled old tasks as scientific
failures or erase cancellation/failure evidence.

All GPU work must use the shared queue and central controller. Never launch GPU
scripts directly or override assigned CUDA_VISIBLE_DEVICES. 70B tasks need two
GPUs atomically; a first queued two-GPU task can leave one GPU idle until another
is free. Queue names: public `dsref20-<model>`, private
`dsref20-private-<student-prefix>`, historical `dsref-stream-<model>-bNN`.

The user authorized this experiment ahead of others. Persistent exact-root rules
are in SQLite `experiment_priorities`, managed by
`Queue.set_experiment_priority(root, priority, approval)`. They cover future tasks;
GPU eligibility and running reservations still apply. Inspect rules before changes.
A controller service drop-in was installed for priority support; inspect
`systemctl --user cat genealogy-controller.service` before updating it. Do not
stop per-task executors to update the controller.

Request failures must remain local: record/hold the affected pair and continue
other requests, including requests for that teacher. Unknown prior request outcomes
must not globally block new work. Failed scoring tasks similarly do not stop unrelated
groups. Complete scientific outputs still require complete paired coverage.

## Private extension cautions

`private20.py` and `private20_configs.json` describe 34 pinned private students,
reusing the public baseline responses and matching references. It runs separately
and has no private answer-key evaluation. Inspect current queue before any action.

Five Apertus students use cached `de732cc1` as an explicitly marked proxy because
the official base is access-gated. Its equivalence to the base is unproven;
self-comparison gives ties and cannot identify that model's own teachers.

The existing private config records read-only snapshots in
`/var/cache/genealogy-hackathon/hub`; do not copy or redownload them. Keep
HF_HOME=/home/team02/hf-cache for tokenizers/references and follow current repository
cache instructions. There are concurrent shared model-cache edits; preserve them.

## Handoff boundaries

No new GPU work or official submission is requested by this handoff. Public reports
are finished; the private extension may still be active. The later explicit generation-completion request authorizes the original 200-point
generation resume only. Do not restart scoring, cancel other agents' work, or
submit official predictions implicitly.
Read root `AGENTS.md` and private `AGENTS.local.md` first. Preserve unrelated dirty
files and user research notes. Commit/push completed task edits to main by default.
