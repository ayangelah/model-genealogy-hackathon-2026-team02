# Shared-dataset Gemma shadows

## Methods & Config

| Category | New training data | Fixed evaluation probes / old shadow training data |
| --- | --- | --- |
| Reasoning | FOLIO | BBH |
| Math | MATH algebra | OMI2 |
| Instruction following | IFBench | IFEval |
| Agentic | When2Call | Glaive |

Source: `/home/team02/teacher-datasets`, a shared live symlink collection. Frozen
training copies and selection/source manifests are saved in the owned run root
`/home/team02/clay-shared-shadows/2026-12-05-gemma12-80-v1`.

Gemma-4-12B-it, pinned revision 43c9d014b231474fa7212dbb48a762566c2b255d;
BF16 backbone, FP32 rank-16/alpha-32 attention LoRA, dropout zero. AdamW 1e-4,
weight decay zero, clip norm 1, microbatch 1, effective batch 16, 15 updates.
Both activation-checkpointing settings OFF. Resumable adapter, optimizer, RNG,
and sample schedule checkpoints are saved. No pilots, explicitly requested by user.

For seven teachers, use the same 80 prompt IDs per new dataset, selected with seed
20261205 from its first 100 source rows. Exclude normalized exact duplicates and
any normalized prompt matching any old evaluation input. This checks textual
identity, not semantic equivalence. Three shuffled passes yield 240 presentations.

Muse exception: the user requested using only existing responses after the shared
generator was stopped. Use all currently available first-100 Muse responses that
pass the held-out exclusion; freeze them before launch. Three shuffled passes are
extended with shuffled repeats to total 240 presentations / 15 optimizer updates.
Muse therefore has fewer distinct prompts and a different training subset. No new
teacher API requests are made. Interpret any change in Muse attribution with this
confound in mind.

Each new shadow scores the identical 320 old held-out responses for its category
(eight teachers × 20 calibration + 20 test prompts). All base and public-student
scores are reused from the completed category baseline; token/response hashes
must match in analysis. This isolates changes in shadow training data. It does not
test whether evaluating public students on the new datasets helps attribution.

Use the same sparse penalty (0.01 × max positive A-transpose-b), NNLS, and nearest
scaled single baseline. Fit only calibration means; freeze weights before test
RMSE. Report top-teacher accuracy among the two non-null Gemma public students,
null control separately, test reconstruction error, and pure-shadow recovery.
Baseline: 3/8 category/student top predictions correct for all three methods.
With only two non-null students, differences are descriptive, not a reliable
population estimate. Public labels were previously exposed. No official submission.

## Execution and recovery

The initial 28 tasks failed before training due to an optional `hf_device_map`
attribute being absent on the explicit single-GPU Gemma load. Original failures
are retained. The loader now checks actual parameter devices, with CPU regression
tests for CUDA, CPU, meta, wrong-device, and offload-map cases. Replacements record
`supersedes_task_id` and changed pinned code; no unchanged-code automatic retries.

`pipeline.py` is a CPU-only, locked, 24-hour continuation. All GPU jobs use the
shared server SQLite queue. `collect.py --watch` is the laptop-only result
collector and report generator. It writes partial reports only to in_progress;
complete reports go to final_report. Scientific bundles and receipts stay under
`outputs/shared_dataset_shadows` locally. Existing baseline reports are preserved.

## Category scheduling

All four categories are released. The user corrected the temporary category gate:
later training must continue, while available scoring takes priority over training.
Scoring uses separate queue priority groups above all four training groups;
within each stage, math precedes reasoning, IF, and agentic. Previously deferred
entries are superseded with auditable replacements. Running jobs are uninterrupted.
The CPU collector produces results as each category's eight scores finish.

## Superseding correction: math only

The user identified the cross-dataset evaluation as an error. Its apparent math
2/2 result is not the requested same-dataset result. All original continuation
and collection processes are stopped; other categories remain stopped.
`correct_math.py` reuses the eight completed algebra shadows and selects 40
unique algebra prompts from source indices 100–199, excluding normalized text
and IDs used by any shadow (including Muse). The first 20 selected prompts are
calibration and the remaining 20 test. It generates all eight teacher responses
in an isolated directory, leaving the shared generator paused. Each of the eight
shadows, base, and three matched public students scores the identical 320
responses. Existing OMI2 scores cannot be reused for different algebra responses.
The three attribution methods and their hyperparameters remain fixed.
Artifacts: math-same-dataset-v2 under the original remote experiment root.

## GSM8K replacement

User chose existing complete GSM8K data instead of generating algebra evaluation
responses. `gsm8k.py` freezes a shared, normalized-text-deduplicated 80/20/20
training/calibration/test split (seed 20261205). Eight Gemma shadows use the same
80 prompts, 240 presentations and 15 updates, microbatch 1/effective batch 16,
with backbone and head activation checkpointing off. No pilots or API generation.
The continuation queues scoring of the same 320 held-out GSM8K teacher responses
by the eight shadows, base, and three Gemma public students, then computes all
three attribution methods. Other categories and algebra correction remain stopped.

## Algebra resumed alongside GSM8K

User requested resuming algebra once shared coverage became available. The
`--shared-only` correction mode refuses missing inputs and makes no API calls.
It reuses the existing algebra adapters, freezes disjoint algebra evaluation
responses, and queues twelve scorers followed by all three attribution fits.
GSM8K continues independently; other categories remain stopped.

## GSM8K completed results

All eight training and twelve scoring jobs succeeded. Final analysis ran locally
because the server environment lacked SciPy; no GPU reruns. Sparse, NNLS, and
nearest baseline each recover 1/2 non-null public math teachers (both predict
Beam; actual labels Beam and Large), and correctly return no teacher for the null
control. All three recover 8/8 held-out shadows. Same-dataset GSM8K does not
reproduce the cross-dataset algebra-on-OMI2 2/2 result. Results are in
results/gsm8k_attribution.json; tables and matrices in reports/gsm8k.html.

## Explicit GSM8K → original OMI2 test

User requested this cross-dataset comparison after the GSM8K same-dataset run.
`gsm8k_omi2.py` reuses all eight GSM8K adapters, the original frozen 20/20 OMI2
calibration/test prompts and responses, and the original base/public NLL scores.
Only the eight shadow scorers run. Reuse checks pinned model/tokenizer revisions
and response hashes; evaluation checks paired token hashes. Training provenance
remains GSM8K. Compare public predictions against GSM8K→GSM8K, OMI2→OMI2, and
algebra→OMI2; RMSE is directly comparable only across the same evaluation data.

## GSM8K → OMI2 completed

All eight scorers succeeded. Sparse, NNLS, and nearest all predict Beam for both
non-null students: 1/2 correct, null correct. Sparse coefficients are Beam 1.422 +
Maverick .049 for 378bfb1c, and Beam 1.034 + Muse .246 + Maverick .233 for d0f25bd6.
Sparse held-out OMI2 RMSE is .09005/.08017, versus .10093/.08301 for original
OMI2 shadows. Teacher accuracy does not reproduce algebra→OMI2's 2/2 result.
Shadow recovery is 6/8 sparse and 7/8 NNLS/nearest. Comparison tables/matrices:
reports/math_comparison.html. Execution commit bd30a839d5f6b0759cf52d3f9f242ea7650d6572.

## Other categories resumed with corrected evaluation

All 24 FOLIO, IFBench and When2Call shadows had completed before resumption;
none need retraining. User requested resuming their pipelines. Each category
uses a separate `*-same-dataset-v2` run: 40 fixed prompts from source indices
100–199, excluding all training prompt IDs and normalized texts, split 20/20.
Generate only those held-out teacher responses in isolated run directories,
without restarting the shared survey generator. Automatically queue base,
three Gemma public students and eight existing adapters against the same 320
responses, then sparse/NNLS/nearest fits. No pilots or changed training settings.

## Original cached evaluations restored by explicit request

User stopped new evaluation generation and selected original cached evaluation
sets: FOLIO→BBH, IFBench→IFEval, When2Call→Glaive. Existing training is complete.
At resume, 21/24 shadow scorers were already complete; only IFBench Muse and
When2Call Muse/Nemotron need queue jobs. Reuse original base/public scores and
all successful shadow scores. Same-dataset generation remains stopped and its
partial responses are preserved separately. This cross-dataset comparison is now
explicitly requested; it does not establish same-dataset results.

## Completed cached-category comparison

All 32 new shadows and 32 cached-evaluation shadow scorers completed. Sparse,
NNLS and nearest each improve top-teacher accuracy from 3/8 to 5/8 across the two
non-null Gemma public students × four categories; null remains correct 4/4.
Per category old→new: FOLIO→BBH 1/2→1/2; Algebra→OMI2 1/2→2/2;
IFBench→IFEval 0/2→1/2; When2Call→Glaive 1/2→1/2. IF credit means the top
prediction is one of the two true teachers, not recovery of both teachers.
Final report: final_report.html. Frozen results and provenance:
results/cached_categories_{attribution,comparison,provenance}.json.
