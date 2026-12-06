# Does writing style identify a student's reasoning teacher? Follow-up to the pilot

**Answer: no.** Criterion 1 fails for both new students on both feature sets, and
criterion 2 fails as well: the method does not separate "no reasoning teacher" from
"a reasoning teacher". Step 3 (turning ranks into probabilities) was conditional on
criterion 1 and was not done.

Full tables: `tables.md` in this folder. Numbers: `analysis.json`. Script:
`src/experiments/vector_math_reasoning/analyze_reasoning.py`.

## What was run

- Method as in the pilot: per prompt, student features minus its base's features,
  averaged over prompts; teacher arrows against the same base; mean of the eight
  teacher arrows removed; teachers ranked by cosine with the student's residual.
- Features: word unigrams and part-of-speech 3-grams, top 2000 each, answers cut to
  250 words, pooled standardisation. 1000 bootstrap resamples over prompts, seed 0
  (the pilot used 200).
- The cleaning, feature, arrow and bootstrap functions are loaded from the pilot
  script by name, not copied. On the pilot's 14 models alone the harness reproduces
  the reasoning rows of `results/pilot.md` to three decimals (`tables_pilot_only.md`).
- New generations came from the generation session's queue tasks, not from this one:
  `data/pilot/gen_topic/{base_gemma12b,d0f25bd6,378bfb1c}.jsonl`, 50 reasoning
  prompts each, user message only, greedy, 400 new tokens, pinned revisions, task
  commit 252958f. Only their reasoning rows were read.
- Prompts kept: 34 of 50 for both Gemma groups (all drops come from teachers with no
  visible answer), 16 of 50 for the gpt-oss group. No new model had an empty answer.

## All six students (reasoning prompts)

| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | bootstrap P(top 2) | shared-direction coefficient [95% CI] | first and second ranked (cosine) |
|---|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | gemma-4-31B-it | large | unigram | 34 | 1 | PASS | yes | 88% | 0.686 [0.627, 0.803] | large 0.12, nemotron 0.05 |
| d3b3835d | gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 100% | 0.676 [0.663, 0.811] | large 0.21, nemotron 0.14 |
| fc7a68f0 | gemma-4-31B-it | large | unigram | 34 | 2 | PASS | no | 40% | 0.831 [0.754, 0.902] | beam 0.05, large 0.04 |
| fc7a68f0 | gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 86% | 0.798 [0.741, 0.877] | large 0.16, nemotron 0.12 |
| d0f25bd6 | gemma-4-12B-it | muse | unigram | 34 | 5 | **FAIL** | no | 0% | 0.605 [0.540, 0.733] | maverick 0.47, large3 0.15 |
| d0f25bd6 | gemma-4-12B-it | muse | pos3 | 34 | 3 | **FAIL** | no | 0% | 0.730 [0.667, 0.846] | maverick 0.46, large3 0.15 |
| 378bfb1c | gemma-4-12B-it | beam | unigram | 34 | 4 | **FAIL** | no | 0% | 0.680 [0.611, 0.794] | maverick 0.40, large3 0.14 |
| 378bfb1c | gemma-4-12B-it | beam | pos3 | 34 | 7 | **FAIL** | no | 0% | 0.724 [0.661, 0.848] | maverick 0.53, large3 0.15 |
| 397bf05a | gpt-oss-20b | none (control) | unigram | 16 | n/a | | | | 0.855 [0.668, 0.977] | beam 0.12, ergo 0.09 |
| 397bf05a | gpt-oss-20b | none (control) | pos3 | 16 | n/a | | | | 0.855 [0.737, 0.964] | maverick 0.14, large3 0.05 |
| 5ea7dcfd | gpt-oss-20b | none (control) | unigram | 16 | n/a | | | | 0.814 [0.632, 1.015] | beam 0.13, ergo 0.11 |
| 5ea7dcfd | gpt-oss-20b | none (control) | pos3 | 16 | n/a | | | | 0.836 [0.718, 0.969] | maverick 0.15, large3 0.11 |

The d3b3835d and fc7a68f0 cosines differ slightly from `pilot.md` (for example 0.122
against 0.141) because the vocabulary and pooled standard deviation now include the
three new models. Their ranks are unchanged.

## Criterion 1: FAIL

- d0f25bd6: muse ranks 5 (unigram) and 3 (pos3). Not top two, not first.
- 378bfb1c: beam ranks 4 (unigram) and 7 (pos3). Not top two, not first.
- Rank 1 for the true reasoning teacher: 0 of 4 cells for the new students; 3 of 4
  for d3b3835d and fc7a68f0.
- Top two: 0 of 4 new cells against a chance level of 25%. In no bootstrap resample
  did the true teacher reach the top two.
- Both new students instead rank maverick first by a wide margin (cosine 0.40 to
  0.53) and large3 second, on both feature sets. Their residuals agree with each
  other (cosine 0.59) although their reasoning teachers differ.

## Criterion 2: FAIL. The method cannot tell "no teacher" from "a teacher"

Shared-direction coefficient on reasoning prompts:

| | unigram | pos3 |
|---|---|---|
| four students with a reasoning teacher | 0.61 to 0.83 | 0.68 to 0.80 |
| two controls without one | 0.81, 0.86 | 0.84, 0.86 |

The controls are not smaller; they are at or above the top of the taught range, and
the intervals overlap. Restricting every group to the same 16 prompts gives the same
picture (taught 0.65 to 0.82 and 0.71 to 0.77; controls unchanged). The controls use
a different base and fewer prompts, so the comparison is not clean, but nothing in it
supports the coefficient as a detector of reasoning distillation.

## Criterion 3: the earlier result, and why it did not generalise

d3b3835d and fc7a68f0 still rank large first or second in all four cells. The answer
keys explain why that was weak evidence about reasoning in particular:

| student | reasoning | math | IF | agentic |
|---|---|---|---|---|
| d3b3835d, fc7a68f0 | large | large | large | large |
| d0f25bd6 | muse | large | large + maverick | large |
| 378bfb1c | beam | beam | inkling + maverick | inkling |
| 397bf05a, 5ea7dcfd | none | beam | ergo | large |

For the two earlier students large is the teacher for every capability, so their
result could not separate "reasoning teacher" from "the student's teacher overall".
d0f25bd6 is the first clean test (reasoning teacher differs from all the others) and
it fails.

## What the maverick result may mean (not tested)

Both new students had maverick as a second instruction-following teacher, and both
point at maverick on reasoning prompts. Two readings fit, and this analysis cannot
choose between them:

- A real maverick imprint that shows on reasoning prompts, which would mean the style
  arrow does not respect capability boundaries.
- An answer-length artefact. maverick and large3 are the two teachers that do not
  think before answering and give the longest visible answers (224 and 211 words kept
  on average, against 49 to 132 for the others). Both students write more than their
  base (212 and 203 words against 186), which alone would point at those two.

Either way the ranking does not track the reasoning teacher.

## Limits

- Two new students, one base, 34 prompts, two feature sets. No correction for the
  number of cells.
- Sixteen reasoning prompts are lost because large, ergo and nemotron often return no
  visible answer; the teacher arrows rest on the prompts those teachers found easy.
- Part-of-speech features move in the third decimal with the order in which models
  are tagged (spaCy batching). The order follows the pilot's.
- Step 3 was not done because criterion 1 failed. No private students should be
  generated for this method on the strength of these results.
