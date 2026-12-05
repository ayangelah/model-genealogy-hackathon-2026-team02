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
