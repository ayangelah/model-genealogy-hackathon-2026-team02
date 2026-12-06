# Dataset-specific reference NLL

| Category | Datasets | Prompts per dataset |
| --- | --- | ---: |
| reasoning | BIG-Bench Hard; StrategyQA | 200 |
| math | GSM8K; OpenMathInstruct-2 | 200 |
| IF | IFEval; Tülu Persona IF | 200 |
| agentic | Glaive Function Calling v2; ToolBench | 200 |

## Methods & Config

64 concurrent CPU API requests, eight teachers, 12,800 generations. Retain exposed reasoning and final text separately and concatenate for scoring. Same reference-based metric as reference_nll: mean reference completion NLL minus student completion NLL; first 2048 completion tokens; BF16, batch 1, checkpointing disabled. Carry forward corrected GPT-OSS assistant-body boundary. Use the pinned nine public students and four references from reference_nll configs. All GPU work goes through the shared queue, including representative/longest loss validation. Two GPUs are assigned atomically to 70B tasks.

Freeze and hash all 72 dataset/student teacher-ranking lists before reading answer-key contents in this pipeline. Evaluate category-specific top-1 membership, teacher AUROC, and secondary any-category membership. No-positive categories and ties are explicit. This is public-set analysis; prior experiments used public labels.

Prompt sampling is a deterministic convenience sample: balanced BBH configurations; shuffled spread windows for other datasets; distinct prompt strings. Agentic datasets use next-action probes and do not execute tools. Source snapshots and exact frozen prompt digests are recorded in dataset_manifest.json. Full raw generations and scoring artifacts remain outside Git.

| Artifact | Location |
| --- | --- |
| Local inputs and recovered results | outputs/dataset_reference_nll |
| Server run | /home/team02/clay-dataset-reference-nll/2026-12-05-eight-datasets-v1 |
| Live progress | in_progress.html |
| Final rankings and evaluation | final_report.html |
| Detailed configuration | methods.html |

## Generation concurrency adjustment

User requested increased parallelism. Resume from completed durable responses at 128 CPU workers: 18 per teacher except Large 3 (2 workers, initially one request start per 3 seconds). Each teacher has independent shared 429 backoff, so throttling does not exhaust other teachers’ capacity. Known exhausted HTTP 429 requests are explicitly reconciled before retry; uncertain billed requests remain held. Original configuration, launch receipt, logs, and cumulative spending are preserved.

## Streaming scoring

Freeze each teacher × dataset group after all 200 responses are durable. A CPU sidecar batches newly ready groups across datasets into one queued task per model, with at most one outstanding task per model. The shared GPU queue retains ownership of GPU assignment. Input snapshots are immutable and hashed. Aggregation combines chunks by dataset and model and rejects missing or duplicate response pairs before freezing the 72 rankings; answer keys are read only after that freeze. Progress measures 832 model × teacher × dataset groups rather than a fixed number of tasks.

The existing CPU generator continues at its pinned commit. The streaming sidecar owns downstream scoring and final evaluation; its queue receipts deliberately trigger the original generator's duplicate-submission guard after generation completes, suppressing the old all-at-once submission. The handoff and both source commits are recorded separately.

## Live partial report

The report opens with student-by-dataset summary tables showing the current leading teacher, NLL drop, and complete-teacher coverage, including explicit ties and pending comparisons.

`reports/partial_results.html` is a separate laptop-rendered report refreshed by the existing watcher. It shows matched student/reference NLL differences and counts for each student, dataset, and teacher. Only complete 200-prompt cells enter provisional teacher rankings and heatmaps; incomplete means are marked because scoring proceeds by sequence length. Missing teachers remain explicit. Read-only snapshots exclude failed tasks and validate pair identity, duplicates, and completed score hashes. No answer keys are read, and final-result artifacts are not modified. The report displays its last successful snapshot time and reloads every minute while visible in the browser.

## Failure isolation

Provider errors hold only the affected teacher/prompt pair for reconciliation. Workers continue to later requests, including requests for the same teacher. On resume, uncertain prior requests are held individually while all unattempted work proceeds. Completed outputs and prior charges are preserved. An incomplete dataset is never marked complete. A failed GPU scoring task likewise remains recorded for repair while unrelated groups and models continue through the shared queue. Final rankings still require complete, duplicate-free coverage. Explicit operator stop signals remain available.

## Queue priority

The user requested this experiment ahead of all other queued work. A persistent
shared-queue priority rule matches the exact experiment root, covering current
and future scoring batches. Existing running tasks and GPU reservations are
preserved; the controller assigns capacity as it becomes free.

## 20-point baseline

User replaced the 200-point run with 20 shared prompts per dataset per teacher.
All excess generation and outstanding old scoring tasks were cancelled. Select
20 prompt IDs per dataset with durable responses from all eight teachers,
without using answer labels; this is an availability-biased convenience subset.
Reuse reasoning and final text exactly. Score 1,280 responses on each of nine
students and four references (16,640 model-response scores). Freeze 72 rankings
before answer-key evaluation. The baseline has a separate run directory ending
`eight-datasets-20-v1` and queue names `dsref20-<model>` at highest queue priority.

The 20-point baseline's provisional results are in
`reports/baseline20_results.html`, generated by `baseline20_report.py` from
read-only task snapshots. Heatmaps show only complete 20-response cells;
answer-key evaluation remains deferred until all 72 rankings are frozen.

The initial dataset-organized baseline report has been replaced in place by a
student-first report. Each dataset table ranks all teachers by mean paired NLL
improvement, shows raw student NLL, and counts outright and tied per-prompt wins.
All teachers use the same available prompt intersection; coverage below 20 is
explicitly provisional. The win/tie and shared-coverage calculation has a synthetic
regression test.

At the user's explicit request, answer-key teacher annotations were added before
all 70B scoring completed; `report_label_reveal.json` records that read on the
server. Each student now begins with teachers by fine-tuning category, and dataset
headings include their category. Annotation does not affect computed rankings or
wins. The earlier no-label-access statement applies only to the earlier report.

## Private 20-point extension

Score all 34 pinned private students on the exact frozen 1,280 baseline responses
(43,520 student-response scores), reusing the four matching public reference
artifacts. CPU preparation downloads missing pinned weights only into the shared
HF cache, two models concurrently, and enqueues each ready model immediately.
Failures remain model-local. All GPU scoring uses the prioritized shared queue;
70B preparation is ordered last. No official submission is made.

The official Apertus-v1.5-8B reference is access-gated. The five Apertus students
use cached de732cc1 as an explicitly marked proxy, following prior workstreams;
its equivalence to the official base is not established here. The de732cc1
self-comparison necessarily produces ties and cannot identify its own teachers.
Other private families use the same actual references as the public baseline.
Outputs include per-dataset rankings and outright/tied prompt wins, with no
private answer-key evaluation. Queue names: `dsref20-private-<student-prefix>`.

## Dirichlet probability estimates (α=2)

Outright per-prompt teacher wins update an independent eight-teacher Dirichlet(2,…,2)
prior in each student × dataset cell. Posterior means are `(wins + 2)/(sum(wins) + 16)`;
tied prompts are excluded, and no-win cells retain the uniform prior. Category
probabilities average the two dataset posterior means with equal weight.

Binary Brier scoring uses answer-key `ground_truth[category][teacher] > 0`, includes
zero-positive and multi-positive categories, and averages across all teacher labels.
The category-level score is **0.082100909** (288 labels); separate dataset scoring is
**0.083705740** (576 labels); uniform-prior baseline is **0.085937500**. The simplex
win-share probabilities are not calibrated independent teacher-presence estimates.

Full posterior parameters, counts, probabilities, targets, input hashes, and scores:
`results/dirichlet_alpha2.json`. Report: `reports/dirichlet_alpha2.html`.

Cache correction: all 34 pinned private snapshots already exist under
`/var/cache/genealogy-hackathon/hub`, with every indexed weight shard present.
Redundant CPU downloads were stopped. Remaining tasks load those snapshots
read-only by absolute path; HF_HOME stays `/home/team02/hf-cache` for references
and tokenizers. No weights were copied, moved, or deleted. Existing GPU jobs and
completed scores are preserved; resumption discovers submitted models in SQLite
and queues only models not already submitted.

### Revised pooling and threshold

User revision supersedes category averaging above: add the two datasets' outright-win
counts, apply the α=2 prior once, then zero posterior means strictly below 0.1 without
renormalizing. All 288 binary predictions remain in the Brier denominator, including
zeroed predictions. Pooled Brier before threshold: 0.084768282; after threshold:
0.086597399 (153 predictions zeroed). The report includes student Brier scores and
shares of total squared error, sorted highest first. Each student contributes 32
binary predictions with equal weight.

### Cutoff removed

Latest user revision removes zeroing. Both datasets' win counts remain pooled and
α=2 is applied once per student/category. Use posterior means directly, including
values below 0.1. Current overall Brier: **0.084768282**. Student error summaries
and report headings are recomputed from these unthresholded probabilities.

## NLL-difference probability report

Separate report using continuous reference-minus-student mean completion NLL,
pooled over both datasets (40 equally weighted prompts per category). Apply
softmax with fixed T=1 nat/token to these eight pooled teacher improvements.
This normalizes geometric-mean per-token likelihood ratios; it is a relative
weight estimate, not a calibrated teacher-inclusion probability or a Bayesian
posterior over distillation histories. No cutoff, rank counts, or label fitting.

Overall binary teacher-presence Brier: **0.082206234** over 288 predictions;
uniform baseline: **0.085937500**. Per-student errors, answer-key annotations,
category probabilities, and raw pooled NLL improvements use the same presentation
as the Dirichlet report. Files: `reports/nll_softmax.html`, `results/nll_softmax.json`.

## Original generation completion resumed (2026-12-05)

User requested all eight original datasets, 200 prompts each, all eight teachers.
Generation-only runner at `c136f861727aeee5cb976433047e7cb674df7ebb` preserves the
10,344 existing responses and their $17.137891275903964 recorded API cost. It
resumes 2,456 missing pairs, authorizes retries of interrupted/failed pairs with
durable receipts, and performs at most three passes. Unknown prior attempts may
have incurred additional charges; prior request/raw/billing evidence is retained.
No GPU scoring is launched by this runner. Completion requires 12,800 responses;
server `generation_resume_finished.json` records its final success or incomplete
status. Launch and progress receipts live in the original 200-point run root.
