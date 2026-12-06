# Reasoning column from the teammate loss scores: not adopted

**Result: the calibration rule was not met, so no reasoning column was applied and `assembly/final_candidate_math_reasoning.json` was not written.** The best grid setting beats the prior on the mean (+1.5 points) but for only 4 of 7 public students; the rule required 5 of 7.

Sources (read-only): the 20-prompt-per-dataset loss scores of the public run `clay-dataset-reference-nll/2026-12-05-eight-datasets-20-v1` and the private run `2026-12-05-private-20-v1`, read from the queue task outputs exactly as session 2 does. Code: `src/experiments/vector_math_reasoning/reasoning_column.py`, which executes session 2's scripts `bases/clay_private.py` and `bases/math_column.py` with the capability switched from math to reasoning and the output paths changed; the files under `bases/` are not edited. No official submission; 64 dry runs (`loss_grid_dryruns.jsonl`).

## 1. Ranking

bbh and strategyqa pooled, 40 prompts per teacher. Score per teacher = mean over texts of (base loss − student loss) / base loss. Full output for every scored model: `loss_rank.json`, `loss_rank.log`.

## 2. Public check

| student | reference | true reasoning teacher | rank of true teacher | top four by relative drop (bootstrap share of first place) |
|---|---|---|---|---|
| d3b3835d | r-g31B | large | 1 | large +0.558 (50%), inkling +0.557 (45%), beam +0.535 (4%), nemotron +0.438 (0%) |
| fc7a68f0 | r-g31B | large | 3 | beam +0.592 (58%), inkling +0.584 (28%), large +0.577 (14%), large3 +0.507 (0%) |
| d0f25bd6 | r-g12B | muse | 5 | maverick +0.501 (79%), inkling +0.471 (5%), beam +0.469 (16%), large +0.402 (0%) |
| 378bfb1c | r-g12B | beam | 2 | inkling +0.516 (73%), beam +0.495 (22%), maverick +0.482 (5%), nemotron +0.350 (0%) |
| fe289b95 | r-llama70 | beam | 1 | beam +0.579 (100%), inkling +0.463 (0%), large +0.346 (0%), nemotron +0.314 (0%) |
| 397bf05a | r-gpt-oss-20b | none (control) | n/a | inkling +0.262 (74%), maverick +0.231 (26%), large +0.205 (0%), beam +0.203 (0%) |
| 5ea7dcfd | r-gpt-oss-20b | none (control) | n/a | inkling +0.297 (79%), large +0.269 (3%), maverick +0.253 (16%), beam +0.252 (1%) |

- True reasoning teacher first: **2 of 5**. In the top two: **3 of 5**. Chance is 1 of 8 and 2 of 8 per student.
- Controls: the top relative drop is 0.262 and 0.297 for 397bf05a and 5ea7dcfd, against 0.501 to 0.592 for the five students with a reasoning teacher. That is visibly smaller, but it cannot be read as "no reasoning teacher": the two controls are the only public gpt-oss-20b students, and the private gpt-oss-20b students also have small top drops (0.247, 0.287, 0.368). Size goes with the base family.
- inkling is the top teacher for 29 of the 40 scored students that differ from their base, including both controls. The ranking carries a strong teacher effect that is not about the individual student.

## 3. Calibration by dry run

Seven distilled public students. Start: each student's leave-one-out base-rate prior at s = 0.75 (as stored in `assembly/dryruns.jsonl`). The reasoning entry gets p1 on the top teacher and p2 on the second; other reasoning entries of the prior stay, as in session 2's math column.

| p1 | p2 | mean | change vs prior | students above prior (of 7) | worst change | 378bfb1c | 397bf05a | 5ea7dcfd | d0f25bd6 | d3b3835d | fc7a68f0 | fe289b95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prior only | | 66.32 | | | | 55.7 | 66.6 | 66.6 | 63.7 | 69.7 | 69.7 | 72.3 |
| 0.5 | 0.2 | 67.80 | +1.47 | 4 | -5.8 | 62.7 | 63.6 | 63.8 | 69.3 | 73.2 | 63.9 | 77.9 |
| 0.5 | 0.4 | 67.79 | +1.47 | 4 | -8.5 | 67.0 | 62.4 | 63.6 | 68.2 | 70.6 | 61.2 | 81.7 |
| 0.5 | 0.6 | 65.60 | -0.72 | 3 | -15.5 | 70.0 | 59.1 | 63.1 | 65.1 | 63.6 | 54.2 | 84.1 |
| 0.7 | 0.2 | 67.10 | +0.78 | 4 | -14.2 | 64.3 | 59.7 | 59.9 | 71.0 | 78.8 | 55.5 | 80.5 |
| 0.7 | 0.4 | 67.10 | +0.77 | 4 | -16.9 | 68.6 | 58.4 | 59.6 | 69.8 | 76.2 | 52.8 | 84.3 |
| 0.7 | 0.6 | 65.44 | -0.88 | 3 | -20.2 | 71.6 | 55.1 | 59.2 | 66.8 | 69.2 | 49.5 | 86.8 |
| 0.9 | 0.2 | 65.42 | -0.91 | 4 | -20.4 | 64.8 | 54.3 | 54.5 | 71.4 | 81.6 | 49.3 | 81.9 |
| 0.9 | 0.4 | 65.75 | -0.57 | 4 | -20.7 | 69.0 | 53.1 | 54.3 | 70.2 | 79.0 | 49.0 | 85.7 |
| 0.9 | 0.6 | 64.48 | -1.85 | 4 | -21.5 | 72.0 | 49.9 | 53.8 | 67.2 | 72.0 | 48.2 | 88.1 |

- Best mean: p1, p2 = 0.5,0.2 at 67.80, +1.47 over the prior, above the prior for 4 of 7. No setting is above the prior for more than 4 of 7.
- The three best means are 67.80, 67.79 and 67.10; the tie-break rule does not come into play because no setting reaches 5 of 7.
- **Not adopted.** Who loses: the two controls in every setting (a reasoning cell is always wrong for them) and fc7a68f0 (true teacher ranked third). Who gains: d3b3835d, fe289b95, 378bfb1c and d0f25bd6. The last one gains although its reasoning teacher muse is ranked fifth; its top teacher maverick is one of its instruction-following teachers, and the scoring rule fitted earlier credits a teacher used for any capability.

## 4. Assembly

Not done, as the rule requires. `assembly/final_candidate_math_safe.json` was not read or changed.

## Limits

- Seven public students, of which two are twins with identical keys and two (d3b3835d, fc7a68f0) share one key; 40 prompts.
- Apertus students are scored against de732cc1 as a stand-in base (session 2's choice), not against the Apertus base.
- The 5-of-7 rule counts the two controls, for which any reasoning cell is a loss by construction. Among the five students with a reasoning teacher the best setting is above the prior for 4 of 5.
