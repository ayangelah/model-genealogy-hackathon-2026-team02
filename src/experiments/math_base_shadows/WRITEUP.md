# Math shadows on smaller additional bases

## Methods & Config

Train eight known-teacher MATH-Algebra shadows on each of GPT-OSS-20B and Apertus-v1.5-8B. GPT-OSS supplies references for two public and three private students; Apertus supplies references for five private students. Use the true pinned Apertus base, not its private-student proxy. Existing Gemma12 algebra adapters are retained. Gemma31 and Llama70 are excluded by the user's request to skip larger/slower bases. Previous cancelled four-category jobs remain cancelled.

Copy the exact frozen per-teacher inputs, prompt split, seed and recipe from the eight completed Gemma12 MATH-Algebra jobs. Seven teachers have 80 unique examples and three shuffled epochs. Muse retains its original 75-example exception, repeated to 240 presentations. All have 15 AdamW updates at constant 1e-4, effective batch 16, microbatch 1, no weight decay, pre-clipping norm limit 1. Rank-16, alpha-32, dropout-zero LoRA covers text attention q/k/v/o projections. Backbone BF16, adapters FP32, completion-only per-example mean loss, 2048 response-token cap. Backbone/head activation checkpointing remain off. Save adapter, optimizer, RNG and sampler state every update.

GPT-OSS uses BF16-dequantized cached experts and the corrected assistant-final response boundary. Apertus uses its declared conditional-generation model class and text-attention projections, with its native chat template. The shared loader validates actual GPU parameter placement, including models lacking optional `hf_device_map` metadata.

No new teacher calls, downloads, memory benchmarks, or pilots: same direct-training formula as the completed algebra run. CPU preflight verifies every frozen response hash, prompt selection, tokenizer boundary, and 240-presentation schedule. Both models reserve one GPU per job. Total reservation estimates: 600 seconds per GPT-OSS job; 300 seconds per Apertus job, including loading, training, checkpoints and artifact writes. Priority remains the user's previously specified 1.

Only training is queued here. No attribution or quality result is implied by successful submission. Execution IDs, pinned commit and names are preserved in results/launch_receipt.json. Frozen launch configs are under configs/. Remote root: `/home/team02/clay-math-base-shadows/2026-12-05-algebra-small-bases-v1`.

## Two-GPU recovery

Fourteen original jobs completed all 15 updates. GPT-OSS Large3 and Muse exhausted single-GPU memory after update 3 in eager attention. Replacements `mathalg-oss20-{large3,muse}-r1` resume the saved adapter/optimizer/RNG/schedule checkpoints on two assigned GPUs. The original scientific configuration hash, objective, precision, learning rate, example schedule and checkpointing-off policy are preserved; device placement and reservation count change. Original failed attempts remain in the queue history. Receipt: results/resume_two_gpu_receipt.json.

## Larger bases authorized

The user subsequently requested the previously skipped bases. Add eight MATH-Algebra shadows each for Gemma-4-31B-it and the official cached meta-llama/Llama-3.1-70B-Instruct reference, preserving the same frozen inputs and recipe. Use two GPUs for Gemma31 and four for Llama70 with balanced BF16 placement and checkpointing off. Total reservation estimates are 900 and 1800 seconds respectively. Both retain priority 1; no pilots. The official Llama pinned reference matches the existing public/private reference-NLL configs. Root: `/home/team02/clay-math-base-shadows/2026-12-05-algebra-large-bases-v1`. Configs: configs_large/. Launch: `python3 src/experiments/math_base_shadows/launch.py --group large`. Receipts: results/launch_large_receipt.json.

## Verified launch status

All 16 smaller-base adapters completed all 15 updates, including both two-GPU GPT-OSS recoveries; immutable completion records are in results/small_bases_status.json. Eight Gemma31 algebra jobs were submitted. Llama70 was not submitted: the live queue now classifies estimates below 3600 seconds as short jobs and caps them at two GPUs. Its four-GPU / 1800-second request was rejected. A user decision on a narrow four-GPU exception versus a two-GPU attempt is pending; no runtime estimate was inflated. Partial launch evidence is in results/launch_large_receipt.json.

## Four-GPU Llama approval

User approved the four-GPU exception. The eight Llama70 configs explicitly select the long lane with recorded approval; estimates remain 1800 seconds and priority remains 1. They may reserve only GPUs 2–7. The shared queue defaults and existing tasks are unchanged. The systemd controller receives the tested scheduler update through an isolated pinned worktree; independent task executors survive the controller restart.

## Private math attribution handoff

User authorized OMI2 scoring plus private-student fits and selected sparse top
teacher only for the replacement math column. `score_omi2.py` queues completed
additional-base adapters; `private_math.py` reuses exact response/token/model
matched base/private caches, scores missing rows through the shared queue, and
fits sparse, NNLS and nearest on the original 20 calibration / 20 test prompts.
Each student uses its own true base; Apertus uses the pinned official base and
canonical tokenizer rather than the former private-student proxy. Incomplete
shadow bases produce explicit blocked entries, never cross-base substitution.
Top-teacher draft entries are one-hot 1.0 choices, not calibrated probabilities.
Input rubric: user-specified final_81.74.json, copied unchanged to local outputs.
Only private math entries with complete fits will be replaced in a separate
output; public entries and all non-math fields are preserved exactly. No official
submission. Remote fit root: 2026-12-05-private-math-fits-v1 under this workstream.

## 50/50 math blend

User revised the replacement rule: for each private student with a complete fit,
set each math teacher value to 0.5 × original rubric value + 0.5 × sparse-top
one-hot prediction. Omitted cells default to zero (teacher-wide values remain
fallbacks). No normalization across teachers. Public entries, non-math fields,
and private math entries lacking complete fits are preserved. The input file is
untouched; the separate local output is final_81.74_math_blend50.json in outputs.
The local collector updates it as matched-base fits arrive and saves a coverage
manifest distinguishing completed updates from unchanged fallback entries.

## Final private coverage: 27 students

User excluded Gemma31 and Llama70, explicitly retaining Gemma12. Cancel this
workstream's outstanding Gemma31 scoring; preserve all trained/scored artifacts
and other workstreams' jobs. Blend only Gemma12 (19), GPT-OSS (3), Apertus (5).
The five Gemma31 and two Llama70 private rubric entries remain unchanged.

## Final restriction: Gemma12 and GPT-OSS only

User stopped everything else in this pipeline. Cancel outstanding Apertus
scorers and exclude its five private students from blending as well. Final
coverage is 22 private math entries: 19 Gemma12 and 3 GPT-OSS. The remaining
12 private entries retain the input rubric exactly. Completed excluded scores
are preserved, not used in the output. No unrelated workstream is interrupted.
