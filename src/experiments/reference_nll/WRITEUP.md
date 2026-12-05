# Batch pilot (2026-12-05)

Six queued reference-only workloads completed in 64.5 seconds. All 29 measurements or OOM outcomes are saved in pilot_results.json and rendered in reports/batch_pilot.html. Each workload uses 16 length-sorted examples, BF16, checkpointing disabled, and one timed pass after warmup. Representative throughput peaks at batch 2 for all references, but all larger batches fail the preset 0.002 nats/token maximum per-example mean NLL agreement threshold on at least one workload. Batch 1 remains validated; main scoring stays paused. No answer keys read.

## Kernel audit

Three concurrent queue tasks finished within 44.1 seconds. Actual CUDA traces verify cuDNN Flash plus CUTLASS memory-efficient attention for Gemma 31B (50+10 calls) and Gemma 12B (40+8 calls), consistently across median, longest, and batch-2 longest inputs. GPT-OSS uses eager attention with separate GEMM and softmax kernels, no fused attention observed. Saved kernel_audit_results.json and reports/kernel_audit.html; compressed full traces retained on the server. No scoring implementation changed.

## Ninth student: Llama

Reference selected by blind tensor fingerprints: meta-llama/Llama-3.1-70B-Instruct at 1605565b47bb9346c5515c34102e054115b4f98b. Ten tensors spanning embeddings and layers 0/40/79, with 768 sampled values each, are consistently closer than Llama 3.1 Base or 3.3 Instruct. Evidence: llama_reference_evidence.jsonl. This is strong parent-checkpoint evidence, not whole-checkpoint identity. All 30 reference shards (141.1 GB) and existing weights-only student tensors remain in /home/team02/hf-cache.

Both scoring jobs use BF16, batch 1, checkpointing off, and two H100 GPUs each. Each GPU has its own shared-queue reservation; a primary task uses both only while its paired companion is running on the same host. Weights-only loading validates every key and shape against the reference configuration and loads directly from cached shards. The first score is checked against model-provided loss. No quantization or CPU offload. Original eight-student results remain separate; manifest_all9.json produces a new results-all9 frozen ranking after all scores complete, without consulting answer keys.

## GPT-OSS message-boundary correction

The original GPT-OSS generation template ended at `<|start|>assistant`; the scorer appended response text before the channel/body separator. All 4,800 GPT-OSS model scores were rerun with `<|channel|>final<|message|>` appended, preserving original prompt/date tokens, every response token, model revisions and BF16 batch-1 scoring. Both student and reference inputs are identical per pair. The original artifacts remain immutable.

The three queued jobs completed in 190.4 seconds. All 4,800 row comparisons passed; first-score NLL agrees with the model loss. Corrected top teachers are inkling (0.524357) for 5ea7dcfd and maverick (0.491720) for 397bf05a. No answer keys read.

Use `manifest.gptoss_corrected.json` or `manifest_all9.gptoss_corrected.json` for future aggregation; the latter preserves the separate Llama work. The corrected eight-student snapshot and all 12,800 pairs are at `/home/team02/clay-reference-nll/2026-12-05-omi2/gptoss-boundary-v1/results`. Model-level token losses live in the three queue output directories recorded in `gptoss_boundary_results.json`. Report: `reports/gptoss_boundary.html`.
