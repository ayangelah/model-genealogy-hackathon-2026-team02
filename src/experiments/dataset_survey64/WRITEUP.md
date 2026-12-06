# 64-dataset candidate survey

Selection and methods: [README.md](README.md).
Frozen manifest: [dataset_manifest.json](dataset_manifest.json).

Previous expansion stopped at 6,210 responses on user request. All earlier artifacts preserved.
Target: 64 datasets with 50 paired prompts across eight teachers.

Execution commit: `76423fa097c49e4c0e49a54c97e1834814f43ffb`. Launched with 256 dynamic workers, 6,399 reused responses, and 19,201 missing responses.
Shared live view: `/home/team02/teacher-datasets/survey50/`. Server launch receipt: `/home/team02/clay-dataset-survey64/2026-12-05-first50-v1/launch_receipt.json`.

## MATH–Algebra extension to 90 prompts

User requested 40 additional examples beyond the 50-prompt survey. Reuse first-90 responses from the stopped expansion: 705/720 available, leaving 15 Muse responses to generate. Separate run root `/home/team02/clay-dataset-survey64/2026-12-05-math-algebra90-v1`; execution commit `2562686ef0ccb58d84e9ef5f73855a01471753ba`. Live shared view `/home/team02/teacher-datasets/math_algebra90.jsonl`. The 64-dataset survey retains its exact 50-prompt target and runs independently.
