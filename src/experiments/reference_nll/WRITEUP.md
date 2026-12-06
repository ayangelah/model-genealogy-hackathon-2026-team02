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

## Corrected final evaluation

Combined the completed GPT-OSS header correction (three reruns, 4,800 replacement model scores) with the completed Gemma and Llama runs. All 20,800 selected model scores passed row-count, finite-loss, and token-NLL checks. All 14,400 student–teacher–prompt pairs passed exact tokenization and response-hash pairing. Saved local pairs to outputs/reference_nll/corrected9/pairs.jsonl and source manifests plus frozen/evaluation receipts under results_corrected9/. Remote authoritative combined results: /home/team02/clay-reference-nll/2026-12-05-omi2/results-corrected9-v1/. Original runs retained.

Corrected rankings were frozen before answer-key retrieval; the evaluation verifies ranking/pair hashes, temporal order, and that answer-key revisions match the scored student revisions. Top-1 matches a positive teacher flag in any capability for 2/7 distilled students and the math teacher for 1/7. Two no-teacher controls have all 1,600 per-student NLL drops exactly zero and no unique top teacher. Corrected GPT-OSS top choices are inkling (5ea7dcfd) and maverick (397bf05a), replacing large3 in both original runs; both remain misses against the keys. Full sorted scores, graphs, and comparison are in final_report.html, with methods in methods.html. No label-informed scoring changes were made.

## Per-prompt ranks and wins

Post-hoc analysis of the unchanged 14,400 corrected pairs: rank candidate teachers by NLL drop within each shared prompt, then average ranks (lowest wins) or count top-1 wins (highest wins). Exact ties receive midranks and fractional win credit; aggregate ties do not yield a unique prediction. Saved all prompt-level ranks in outputs/reference_nll/corrected9/prompt_ranks.jsonl and summaries/provenance in results_corrected9/prompt_rank_summary.json.

Both methods recover the GPT-OSS math teacher (Beam), raising any-capability hits from 2/7 to 4/7 and math hits from 1/7 to 3/7. Both select Beam for all seven distilled students, so neither outperforms an always-Beam baseline on this sample. The two no-teacher controls remain exact eight-way ties (mean rank 4.5, 25 fractional wins per candidate, zero strict wins). Full per-student teacher labels, ranks, win counts, and graphs: reports/prompt_ranks.html, linked from final_report.html. This same-prompt comparison differs from the paper's independently sorted rank-matched comparison.
