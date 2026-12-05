# Method C: dataset inference (tier01)

Code: `src/experiments/tier01_dataset_inference/` (README.md has the full method).
Predictions: `predictions/dataset_inference.json` (twin-contrast version, dry run 4).

## Settings

- Text set: the full corpus, 1457 teacher answers across 8 teachers and 200 probes,
  Nemotron pilot included. Prompts are rendered with each base's chat template, and
  only the answer is scored, capped at 1024 tokens.
- Features: mean log-prob, zlib ratio, Min-K% (10, 20), Max-K% (10), Min-K%++ (10,
  20) and median log-prob.
- Test: a paired difference against the other teachers on the same prompt, a
  cross-fitted non-negative linear combination, a one-sided t, and 50 splits.
- Calibration: an empirical null (median and MAD), then a likelihood ratio with a
  2-sd shift moving the prior. Cells are capped at 0.03-0.9 for the base reference
  and 0.6 for twins.

## GPU tasks

All 11 tasks ran on commit 0bed9f7 and succeeded, using about 25 GPU-minutes in
total.

| Task | Model |
|---|---|
| b82eca2c | smoke, base_gptoss, 20 texts |
| 487c1ec7 | 1332faaf |
| 830dfa72 | 378bfb1c |
| d20a855a | 397bf05a |
| 6831499e | 5ea7dcfd |
| 1e442521 | base_gemma |
| 811abc79 | base_gemma12 |
| 597df7b2 | base_gptoss |
| d76d89df | d0f25bd6 |
| ce6b4341 | d3b3835d |
| 9da557d6 | f1321ca9 |
| 375da23c | fc7a68f0 |

## Dry runs (4 of 4 used)

1. **Principled default, base reference with calibrated z: 50.99.** This is below
   the 0.22 constant (61.1), so the base-referenced evidence is not membership. Every
   diverged student gains on every teacher's text, and z ranks how learnable each
   style is: ergo and beam are on top for almost every student.
2. **Base reference minus the mean of the other students (removes learnability):
   48.64.**
3. **Gate only (0.02 for the base-identical students, 0.283 for the rest, 0.22 for
   the weights-only student): 62.30.**
4. **Gate plus twin contrast (shipped): 62.17.** Against run 3, the per-student
   scores moved as follows:

   | Student | Run 3 | Run 4 |
   |---|---:|---:|
   | 378bfb1c | 53.7 | 60.1 |
   | d0f25bd6 | 53.7 | 67.6 |
   | 397bf05a | 56.5 | 55.8 |
   | 5ea7dcfd | 56.5 | 49.9 |

   The twin evidence helps the Gemma pair and hurts the gpt-oss pair. The pooled
   score is a tie with run 3.

## Findings

- 1332faaf and f1321ca9 match their base exactly on every text (divergence
  0.000), so they get no teachers. Both score 99.9.
- The twins are near-identical to each other: 378bfb1c/d0f25bd6 differ by
  0.03-0.07 nats/token while each sits about 1.2 from the base, and
  397bf05a/5ea7dcfd differ by 0.03-0.08. fc7a68f0 and d3b3835d are not twins.
- The twin contrast agrees with the identity probes:
  - 378bfb1c is more member-like than its twin on inkling texts in all four
    capabilities (z 2.9-7.1).
  - d0f25bd6 is more member-like on Mistral Large IF (z 4.3) and large3 math
    (z 4.4), and also on maverick math (z 8.1).
  - The base-referenced z contradicted the Mistral hint for d0f25bd6: large and
    large3 came out negative.
- Top teachers per capability (cells above the base rate) are in the table below.
  All other diverged students are flat at 0.283.

  | Student | Reasoning | Math | IF | Agentic |
  |---|---|---|---|---|
  | 378bfb1c | inkling | inkling, ergo, beam | inkling | inkling, ergo |
  | d0f25bd6 | muse (0.38) | maverick, large3 (0.30) | large | none |
  | 397bf05a | ergo | ergo, inkling, beam | maverick | none |
  | 5ea7dcfd | none | muse, large3 | beam, inkling | ergo, inkling |

- For the orchestrator: the gate implies a presence rate of about 0.28 among the 7
  non-identical public students, rather than 0.22.

## Caveats

- Agentic answers are short JSON, often identical across teachers (16 of 50 pids
  have 8 distinct texts), so agentic contrasts carry little signal.
- The scored Gemma prefix is the full-conversation template, without the empty
  thought channel of the generation prompt. Students may have been trained on that
  format and the base not, which inflates the base-referenced shift.
- Twin evidence cannot see teachers that both twins share.
