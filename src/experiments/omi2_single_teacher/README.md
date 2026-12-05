# Old OMI-2 single-teacher baselines

Eight small Gemma-4-12B-it LoRA students, each distilled from one teacher's cached
old OMI-2 responses. Explain only the three public students with that exact base.
Gemma-12B and Gemma-31B each have three public students; choose 12B for speed.

## Methods & Config

`config.json` freezes model revision, hashes, seed, and the common prompt split:
128 training, 32 calibration, 40 test. The 200 old prompts are split by prompt,
never by response. No new API generations or public-student inference is needed.
Only the math domain is measured. Earlier experiments exposed public labels;
this experiment is not a blind evaluation. No label-dependent hyperparameters.

Three epochs, 24 optimizer updates, batch 1 accumulated to 16, AdamW 1e-4,
constant learning rate, no weight decay, gradient clipping 1.0. LoRA rank 16,
alpha 32, zero dropout, text-attention q/k/v/o projections only. Backbone BF16,
adapters FP32; response-only mean token loss, averaged equally over examples.
Maximum 2048 response tokens with the existing exact prompt/body boundary.
Equal examples and steps do not equalize actual token counts across teachers.
Both backbone and head activation checkpointing are disabled through the shared
podrun policy. Save resumable adapter/optimizer/RNG/sampler state every update;
never save or copy full weights. GPU work, including the pilot, uses the shared
server queue and existing cache. PEFT 0.22.0 installs into an isolated workstream
dependency directory; the shared server environment is unchanged.

Pilot: median and longest examples, native/custom loss and gradient agreement,
cached base-score agreement (0.002 nats/token), and a longest-16 gradient
accumulation pass at effective batch 16. Pilot does not update weights. Record
measured memory and runtime before submitting the eight training tasks.

For probe teacher k and training teacher j, A[k,j] is mean base NLL minus shadow
NLL on calibration prompts. b[k] is the corresponding cached public-student
drop. Fit nonnegative w to b ≈ Aw on calibration means; evaluate **fixed w** with
A_test and b_test on independent test prompts. Also compare scale-fitted nearest
pure column and nonnegative L1 regression with fixed penalty fraction 0.01.
Report singular values, condition number, column cosines, raw NLL/rank/win
baselines, known-pure recovery, null control, and held-out reconstruction error.
Bootstrap 1000 paired prompt resamples for coefficient intervals and held-out
error. Leave-one-teacher-out error increases are diagnostics, not calibrated
significance tests. No claim of literal training-token fractions or validated
minority-teacher recall from pure runs alone.

## Commands

```sh
uv pip install --python .venv/bin/python --no-deps scipy==1.16.3
.venv/bin/python src/experiments/omi2_single_teacher/prepare.py
.venv/bin/python -m unittest discover -s src/experiments/omi2_single_teacher
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py deploy
# Commit/push first; use the actual full commit SHA below.
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py pilot --commit SHA
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py sync
# Durable CPU continuation submits all eight only after the pilot passes:
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py continue --commit SHA
# Laptop watcher recovers scores, analyzes, renders, and publishes final results:
.venv/bin/python src/experiments/omi2_single_teacher/watch.py
# Only after the pilot has passed:
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py train --commit SHA
.venv/bin/python src/experiments/omi2_single_teacher/laptop.py sync
.venv/bin/python src/experiments/omi2_single_teacher/analyze.py
.venv/bin/python src/experiments/omi2_single_teacher/render_report.py
```

Raw recovered artifacts: `outputs/omi2_single_teacher/`. Authoritative model,
optimizer, and scoring outputs: the shared queue's per-task `TASK_OUTPUT_DIR`.
Remote deployment: `/home/team02/clay-omi2-single-teacher/2026-12-05-gemma12-v1`.
Each baseline needs 384 training forwards/backwards plus 576 evaluation forwards.
Wall time is estimated only from the measured pilot; no extra GPU rental.

Do not manually submit training if the continuation is active. An explicit
`pilot --commit REPAIRED_SHA --supersedes OLD_ID` may retire a never-started queued
pilot or replace a failed one; running/successful tasks are rejected and all old
records remain. The initial queued pilot was superseded before execution to
support the legacy cache's saved token IDs. CPU preflight verified all 1,600 exact
token sequences and all 184 LoRA target modules before the corrected pilot.
