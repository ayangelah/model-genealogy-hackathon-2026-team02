# Official submissions

| Submission | Submission ID | Submitted (UTC) | Public score | Private score | Contents | Where the record comes from |
|---|---|---|---|---|---|---|
| v2 (`results/submission_v2.json`) | `b007adf7-3db7-4562-861a-28dc71c40493` | 2026-12-05T21:15:02Z | 99.669 | 68.482 | File sha256 `cc8cac2a…9d14ac1e`; server status 201 | `bases/official_v2_receipt.json` |
| v3 | NOT RECORDED on the node | about 22:50, 2026-12-05 | 99.67 | 70.03 | Submitted from the laptop; payload file not confirmed by a receipt | Stated by the user; no receipt file on the node |
| final candidate (`results/assembly/final_candidate.json`) | `abeec38f-4909-4072-ba39-34c22139a1eb` | 2026-12-05T23:42:34Z | 99.669 | 78.384 | Cluster cells, plus base-rate prior on 11 unmatched students, plus 0.05 floor on variants | Stated by the user; no receipt file on the node |
| final variants (`results/assembly/final_variants.json`) | `3d04eb2f-fc89-4923-ac7d-f946ab405c3c` | 2026-12-06T00:49:11Z | not stated | 80.856 | Final candidate with instruction-following cells changed on 16 variants: ergo 0.6 on ten, maverick 0.6 on four, maverick lowered to 0.05 on twelve. File sha256 on the node at 00:52 UTC `ecc13804…5c313bec`; that this exact file was the payload is not confirmed by a receipt | Stated by the user; no receipt file on the node |
| B2 (`results/assembly/final_variants_hedged_v2.json`) | `5c86a76b` (as given; full ID not stated) | not stated | not stated | 80.927 | Teammate file `predictions/official_theirs_private_agentic_mine.json` (team main `2f7efab`) with three cells changed on 7d6c3686: reasoning beam 0.6, IF inkling 0.4, IF ergo 0.4. The user reports 80.997 for the teammate file itself, so these hedges cost 0.07 | Stated by the user; no receipt file on the node |
| sharp v3 (`results/assembly/final_sharp_v3.json`) | `15f58733` (as given; full ID not stated) | not stated | not stated | 81.389 | Teammate file `predictions/official_theirs_private_agentic_mine.json` with the instruction-following sharpening only: ergo 0.85 and maverick 0 on ten variants, maverick 0 on two, maverick 0.85 on four (26 cells) | Stated by the user; no receipt file on the node |

- Only the v2 row is backed by a receipt file under `vector_math/`. The other five rows record what the user reported.
- `results/assembly/final_candidate_meta.json` still says "NOT SUBMITTED"; it was written at 23:27 UTC, before the submission.
- `results/assembly/final_variants_meta.json` still says "NOT SUBMITTED"; it was written at 00:32 UTC on 2026-12-06, before the submission.
- Private score by submission: 68.482, 70.03, 78.384, 80.856, 80.927 (B2), 81.389 (sharp v3). The teammate file that B2 was built on is reported by the user at 80.997; its own submission is not recorded in this file.
- `results/assembly/final_variants_hedged_v2_meta.json` still says "NOT SUBMITTED"; it was written before the submission.
