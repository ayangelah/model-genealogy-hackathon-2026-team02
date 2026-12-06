# Additional eight-dataset teacher generation

| Category | Dataset / config | Contender rationale |
| --- | --- | --- |
| reasoning | [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc), train | Scientific multiple-choice reasoning |
| reasoning | [FOLIO](https://huggingface.co/datasets/tasksource/folio), train | Logical entailment and uncertainty |
| math | [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math), algebra/train | Competition-style symbolic algebra |
| math | [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP), train | Arithmetic word-problem variations |
| IF | [IFBench](https://huggingface.co/datasets/allenai/IFBench_test), train | Verifiable instruction constraints |
| IF | [IFEval-like](https://huggingface.co/datasets/argilla/ifeval-like-data), train | Synthetic combinations of output constraints |
| agentic | [xLAM function calling](https://huggingface.co/datasets/lockon/xlam-function-calling-60k), dataset/train | Tool choice and argument construction; Salesforce source now available under lockon |
| agentic | [When2Call](https://huggingface.co/datasets/nvidia/When2Call), train_sft/train | Tool applicability and abstention |

## Methods & Config

User request: two additional datasets per category, first 200 datapoints, all
eight original teachers, retain reasoning, maximum throughput with even coverage.
This is a CPU API generation workstream; it does not enqueue GPU scoring or training.

Exactly source rows 0–199 are frozen in original order, with no shuffling,
deduplication, answer-based filtering, or substitution. Prompt IDs include source
indices. Source revisions and frozen prompt hashes are in `dataset_manifest.json`.
Viewer API snapshots are checked against unchanged source metadata before/after;
the frozen bytes are authoritative. Raw prompts live outside Git.

FollowBench was considered but rejected because its first 200 English rows contain
empty instructions; IFEval-like has 200 usable initial rows without substitution.
IFEval-like is synthetic and shares the IFEval constraint family, so it is not an
independent taxonomy. MATH uses the algebra subset, not all seven subjects.

Source answers, rationales, formal-logic labels, and target assistant turns never
enter prompts. Reasoning/math/agentic prompts request explanations. IF prompts
remain exact to avoid contradicting their output constraints. OpenRouter
`include_reasoning=true` is used everywhere; exposed reasoning and final content
are saved separately and concatenated in `response`. Unexposed reasoning is not
synthesized, and not every provider necessarily returns a separate reasoning field.

Generation uses all eight pinned teacher IDs from `reference_nll/generate.py`,
temperature 0, max_tokens 4096, provider fallback disabled, and 256 concurrent
requests (32 workers per teacher). Rate pacing doubles every 10 successful seconds;
429s halve the rate and preserve Retry-After cooldowns independently per teacher.

Phase 1 completes every dataset × teacher pair for source rows 0–99 (6,400 responses)
before phase 2 starts rows 100–199 (12,800 total). Within each teacher, requests
interleave datasets in source-index rounds. Failed pairs stay local and get up to
three passes per phase with durable retry authorization receipts. An unresolved
first phase blocks the second phase rather than producing uneven 200-row coverage.
Prior uncertain requests may have incurred costs; receipts remain immutable.

Server run root:
`/home/team02/clay-dataset-expansion/2026-12-05-eight-more-v1`

Inspect `phase.json`, `generation_progress.json`, `generation_complete_100.json`,
`generation_complete.json`, `finished.json`, and `launch_receipt.json`.
Responses and billing records are under `generation/`; original datasets are
preserved in the separate original run root.
