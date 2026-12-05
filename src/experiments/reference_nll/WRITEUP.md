# Batch pilot (2026-12-05)

Six queued reference-only workloads completed in 64.5 seconds. All 29 measurements or OOM outcomes are saved in pilot_results.json and rendered in reports/batch_pilot.html. Each workload uses 16 length-sorted examples, BF16, checkpointing disabled, and one timed pass after warmup. Representative throughput peaks at batch 2 for all references, but all larger batches fail the preset 0.002 nats/token maximum per-example mean NLL agreement threshold on at least one workload. Batch 1 remains validated; main scoring stays paused. No answer keys read.
