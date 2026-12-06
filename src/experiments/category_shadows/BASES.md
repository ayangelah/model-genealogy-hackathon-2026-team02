# Additional base shadow training

User authorized Gemma-4-31B-it and GPT-OSS-20B shadow training with the previous category recipe. `launch_bases.py` reuses the frozen Gemma12 response files and splits for BBH, OMI2, IFEval and Glaive: 8 adapters × 4 datasets per base, 64 total. No teacher API calls or new model downloads. The three formerly missing large3 inputs were completed by the existing Gemma12 pipeline before this launch; those frozen selections are reused too. Pilots cover the exact union of training responses for their base/dataset.

## Methods & Config

The base revisions come from the existing reference-NLL configs. Gemma31 reserves two GPUs with balanced model placement, bounded to 36 GiB of weights per GPU; CPU/disk offload is rejected. GPT-OSS reserves one GPU and dequantizes its cached MXFP4 experts to BF16. Text attention q/k/v/o LoRA only; rank 16, alpha 32, dropout 0; 80 responses, three epochs, 15 updates, effective batch 16, microbatch 1, AdamW 1e-4. Backbone and head activation checkpointing remain off. Preserve full adapter/optimizer/RNG/schedule checkpoints each step.

GPT-OSS uses the previously audited assistant-final body boundary (`<|channel|>final<|message|>`); the tokenizer's completed assistant template is checked before training. Response tokens remain capped at 2048. GPU kernels are disabled to use native differentiable operations for these pilots/training.

Each base/dataset pilot checks median and longest native/custom loss and adapter-gradient agreement (0.002 loss tolerance; 3% relative gradient L2), plus representative and longest effective batches with optimizer-moment memory allocated. Pilot estimate is 300 seconds, hard worker limit 450 seconds. Training reservation estimates are 900 seconds for Gemma31 and 600 for GPT-OSS, conservatively extrapolated from prior 38–43 second Gemma12 pilots and 15-step training, including larger model loading/dequantization and artifact writes. These are queue hints, not training kill deadlines.

`continue_bases.py` runs as a CPU-only user service. It submits individual training jobs to the shared authoritative queue only after each associated pilot succeeds and records `passed: true`. Failed pilots are held, not retried or used to enable checkpointing automatically. Reconciliation checks queue names to recover partially completed submissions without duplicating jobs. No existing job, controller, or GPU reservation is interrupted.

Launch (after commit/push): `python3 src/experiments/category_shadows/launch_bases.py`.
Remote workstream: `/home/team02/clay-category-shadows/2026-12-05-other-bases-80-v1`.
Local receipt: `outputs/category_shadows/other_bases_receipt.json`.

Validation: CPU tests cover GPT-OSS boundaries, text-only adapter targets, pilot gating, and idempotent continuation. Existing category-evaluation tests also pass. GPU correctness and feasibility remain gated by the queued pilots.

## User-directed pilot reduction

The user subsequently requested fewer pilots and no memory testing. The active launch now uses one correctness-only pilot per base, with a median-length example selected from the pooled four-dataset frozen training inputs. It checks native/custom loss and adapter gradients, without longest-example checks, optimizer-moment allocation, or effective-batch stress tests. Each successful check gates all 32 trainings for that base. Both activation checkpointing settings remain off. Original eight queued pilots are retained as cancelled records; consolidation receipts supersede the original launch receipt.
