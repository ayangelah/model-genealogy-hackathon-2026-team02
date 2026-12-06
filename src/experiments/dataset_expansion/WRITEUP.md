# Dataset expansion

Dataset selection and execution definitions: [README.md](README.md).
Frozen source revision and first-200 prompt hashes: [dataset_manifest.json](dataset_manifest.json).
Target: 8 datasets × 200 source rows × 8 teachers = 12,800 responses.
First milestone: every dataset/teacher at 100 responses, before any advances to 200.

This generation workstream does not use student answer keys or official submissions.
No scientific ranking or accuracy result is claimed from dataset selection alone.

Execution commit: `802bb7dc5b890e99c06e2c0d01d932b9579128f8`. Server launch receipt is at
`/home/team02/clay-dataset-expansion/2026-12-05-eight-more-v1/launch_receipt.json`.
Verified live after launch: all eight teachers returned responses; first-100 phase
active; separate exposed reasoning fields present. Completion has not yet been claimed.

User stopped expansion generation at 6,210 responses and replaced the target with the 64-dataset, first-50 survey. Existing artifacts remain intact; no more generation should be launched here implicitly. See sibling `dataset_survey64/README.md`.
