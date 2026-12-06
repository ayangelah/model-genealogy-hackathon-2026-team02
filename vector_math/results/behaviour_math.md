# Behaviour features on math answers

**Result: the behaviour profile meets the criterion, weakly; answer agreement does not.** By profile distance the true teacher is in the top three for 4 of 4 students (ranks 3, 3, 2, 3; never first). By answer agreement it is in the top three for 0 of 4, on only 5 usable prompts. The two students added from `gen_topic/` rank 5 and 8 by profile distance.

## Method

- **Text:** raw files, untruncated visible answers (final-answer channel for gpt_oss), 50 math prompts. The four pilot students and their bases come from `data/pilot/gen/`; `d0f25bd6`, `378bfb1c` and `base_gemma12b` from `data/pilot/gen_topic/` (all three finished, per their meta files).
- **Profile per answer:** word count; sentence count; list or step items; equations; verification or alternative check; restates the question; answer first. The last three and the verification feature are 0 or 1, found by fixed phrase rules. Answer first = the final value first appears in the first fifth of the answer.
- **Standardisation:** each feature minus the mean of the eight teacher means, divided by their standard deviation.
- **(a) Profile distance:** Euclidean distance between mean(student − base) and mean(teacher − base), paired by prompt, on prompts all eight teachers, the student and the base answered. Smaller is closer. Intervals from 1,000 resamples of prompts.
- **(b) Agreement:** final numeric answer taken from `\boxed{}`, else the line after "Final answer" or "Answer:", else the last bold number, else the last number. Answers cut off by the token limit count as no answer. Rate = share of disagreement prompts where the student's value equals the teacher's.
- **Ties:** counted against the true teacher (it must beat, not equal, to take a rank).
- CPU only. No Hugging Face requests, no submissions. Rules and criterion fixed before student results were read.

## Criterion: true teacher in the top three for at least 3 of 4

| Student | Family | True teacher | (a) rank by profile distance | (a) top three in resamples | (b) rank by agreement | (b) prompts used |
|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 3 | 74% | 1 to 6 (tied) | 4 |
| `fc7a68f0` | Gemma 4 31B | large | 3 | 56% | 1 to 6 (tied) | 4 |
| `397bf05a` | gpt_oss | beam | 2 | 78% | 1 to 4 (tied) | 4 |
| `5ea7dcfd` | gpt_oss | beam | 3 | 46% | 1 to 7 (tied) | 1 |
| `d0f25bd6` (added) | Gemma 4 Unified | large | 5 | 25% | 5 to 6 (tied) | 5 |
| `378bfb1c` (added) | Gemma 4 Unified | beam | 8 | 0% | 1 to 4 (tied) | 5 |

- **(a) Profile distance: 4 of 4, criterion met.** Exact ranks 3, 3, 2, 3.
- **(b) Agreement: 0 of 4, criterion not met.** Every true teacher is tied with at least three other teachers at the top, so none takes a top-three rank outright.
- The two added students are outside the four-student criterion. Counting all six, (a) is 4 of 6.

## Why the pass in (a) is weak

- **Never first.** `inkling` or `ergo` is nearest for all four students, whatever the true teacher.
- **Unstable.** The true teacher stays in the top three in 46% to 78% of resamples, against 37.5% by chance.
- **The base does not affect this distance.** Subtracting the same base from both sides cancels: the distance equals the student-to-teacher distance on the shared prompts. The ranking therefore says which teachers the student resembles, not which way it moved from its base.
- **It is mostly answer length.** `large`, `beam`, `inkling` and `ergo` are the four shortest, least list-heavy teachers, and the four pilot students write short answers. Any student with short answers puts `large` and `beam` in or near the top three.
- **The added students fail for the same reason in reverse.** `d0f25bd6` and `378bfb1c` write long answers that restate the question, like their base, and both land nearest `maverick` and `large3`. `378bfb1c` puts its true teacher `beam` last.
- **Token limits differ.** Pilot `gen/` math answers were limited to 400 tokens (1,500 for gpt_oss); `gen_topic/` used 800. Cut-off answers: `d3b3835d` 6, `fc7a68f0` 6, `397bf05a` 1, `5ea7dcfd` 1, `d0f25bd6` 1, `378bfb1c` 2, `base_gemma` 10, `base_gptoss` 3, `base_gemma12b` 3.

## (a) Full rankings by profile distance

**`d3b3835d`** (Gemma 4 31B, true teacher `large`, base `base_gemma`, 45 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | inkling | 1.69 | 1.07 to 3.84 | +0.87 |
| 2 | ergo | 1.74 | 1.06 to 4.20 | +0.88 |
| 3 | **large** | 2.01 | 1.32 to 3.09 | +0.79 |
| 4 | beam | 2.48 | 2.05 to 5.26 | +0.85 |
| 5 | nemotron | 2.72 | 1.33 to 5.84 | +0.62 |
| 6 | muse | 3.08 | 1.62 to 6.13 | +0.57 |
| 7 | maverick | 3.42 | 2.88 to 4.80 | -0.59 |
| 8 | large3 | 4.01 | 2.82 to 5.72 | -0.33 |

**`fc7a68f0`** (Gemma 4 31B, true teacher `large`, base `base_gemma`, 45 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | ergo | 1.85 | 1.60 to 4.24 | +0.78 |
| 2 | nemotron | 1.97 | 1.29 to 3.93 | +0.85 |
| 3 | **large** | 2.14 | 1.32 to 4.31 | +0.69 |
| 4 | muse | 2.27 | 1.52 to 4.11 | +0.83 |
| 5 | inkling | 2.68 | 1.43 to 5.97 | +0.43 |
| 6 | beam | 2.87 | 2.53 to 4.64 | +0.62 |
| 7 | maverick | 3.22 | 2.97 to 4.88 | -0.08 |
| 8 | large3 | 3.75 | 2.64 to 6.05 | +0.06 |

**`397bf05a`** (gpt_oss, true teacher `beam`, base `base_gptoss`, 43 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | inkling | 0.77 | 0.59 to 3.32 | +0.95 |
| 2 | **beam** | 1.23 | 1.03 to 3.44 | +0.93 |
| 3 | ergo | 1.32 | 0.73 to 4.87 | +0.82 |
| 4 | large | 1.91 | 1.12 to 4.09 | +0.72 |
| 5 | muse | 3.21 | 1.94 to 6.61 | +0.21 |
| 6 | nemotron | 3.67 | 1.65 to 7.90 | +0.11 |
| 7 | maverick | 4.35 | 3.87 to 6.34 | -0.08 |
| 8 | large3 | 5.00 | 3.55 to 7.43 | -0.20 |

**`5ea7dcfd`** (gpt_oss, true teacher `beam`, base `base_gptoss`, 32 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | ergo | 1.15 | 0.89 to 1.66 | +0.88 |
| 2 | inkling | 1.47 | 0.46 to 4.67 | +0.96 |
| 3 | **beam** | 1.81 | 1.54 to 4.63 | +0.85 |
| 4 | nemotron | 2.40 | 1.30 to 4.78 | +0.24 |
| 5 | large | 2.64 | 1.18 to 4.02 | +0.54 |
| 6 | muse | 2.80 | 1.61 to 5.06 | +0.20 |
| 7 | large3 | 3.15 | 2.35 to 4.66 | +0.16 |
| 8 | maverick | 4.38 | 3.82 to 6.05 | -0.22 |

**`d0f25bd6`** (Gemma 4 Unified, true teacher `large`, base `base_gemma12b`, 45 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | maverick | 0.87 | 0.60 to 3.31 | +0.73 |
| 2 | large3 | 2.25 | 1.42 to 3.98 | +0.71 |
| 3 | muse | 4.10 | 3.80 to 5.86 | -0.02 |
| 4 | nemotron | 4.21 | 3.64 to 6.06 | -0.02 |
| 5 | **large** | 4.31 | 3.96 to 5.59 | -0.10 |
| 6 | ergo | 4.45 | 4.14 to 5.66 | -0.46 |
| 7 | inkling | 4.48 | 4.12 to 5.57 | -0.46 |
| 8 | beam | 5.29 | 4.97 to 7.10 | -0.61 |

**`378bfb1c`** (Gemma 4 Unified, true teacher `beam`, base `base_gemma12b`, 45 prompts)

| Rank | Teacher | Distance | 95% interval | Cosine of shifts |
|---|---|---|---|---|
| 1 | maverick | 0.78 | 0.62 to 3.54 | +0.83 |
| 2 | large3 | 2.25 | 1.48 to 3.88 | +0.64 |
| 3 | muse | 4.39 | 3.99 to 6.03 | -0.17 |
| 4 | nemotron | 4.53 | 3.83 to 6.47 | -0.20 |
| 5 | large | 4.64 | 4.07 to 6.20 | -0.26 |
| 6 | inkling | 4.71 | 4.23 to 5.92 | -0.48 |
| 7 | ergo | 4.73 | 4.23 to 6.09 | -0.52 |
| 8 | **beam** | 5.63 | 5.07 to 7.53 | -0.70 |

The cosine column compares the direction of (student − base) with (teacher − base); there the base does matter. It was not part of the criterion. By cosine the true teacher ranks 4 (`d3b3835d`), 4 (`fc7a68f0`), 2 (`397bf05a`), 3 (`5ea7dcfd`), 5 (`d0f25bd6`), 8 (`378bfb1c`).

## (b) Answer agreement

- All eight teachers gave a readable final answer on 45 of 50 prompts. They do not all agree on **5** of those: `p011`, `p015`, `p033`, `p044`, `p048`.
- On four of them, one teacher alone differs (`maverick` twice, `muse` twice), so agreement cannot separate the other seven.

| Prompt | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|
| `p011` | 8 | 8 | 8 | 8 | 8 | 30 | 8 | 8 |
| `p015` | 75 | 75 | 75 | 75 | 75 | 30 | 75 | 75 |
| `p033` | 1500 | 1500 | 1500 | 3000 | 1500 | 1500 | 1500 | 1500 |
| `p044` | 288 | 288 | 288 | 648 | 288 | 288 | 288 | 288 |
| `p048` | 4 | 0 | 0 | 0 | 0 | 6 | 4 | 0 |

Agreement rate with each teacher:

| Student | Prompts | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | Own base | Teacher majority |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | 4 | **75%** | 75% | 75% | 50% | 75% | 25% | 75% | 75% | 75% | 75% |
| `fc7a68f0` | 4 | **75%** | 75% | 75% | 50% | 75% | 25% | 75% | 75% | 100% | 75% |
| `397bf05a` | 4 | 75% | **100%** | 100% | 75% | 100% | 25% | 75% | 100% | 75% | 100% |
| `5ea7dcfd` | 1 | 100% | **100%** | 100% | 100% | 100% | 0% | 100% | 100% | 100% | 100% |
| `d0f25bd6` | 5 | **80%** | 100% | 100% | 60% | 100% | 40% | 80% | 100% | 75% | 100% |
| `378bfb1c` | 5 | 80% | **100%** | 100% | 60% | 100% | 40% | 80% | 100% | 75% | 100% |

- Students agree with the majority answer, which is almost always the correct-looking one; that is agreement with seven teachers at once.
- `5ea7dcfd` has one usable prompt. The other pilot students have four.
- 50 prompts of this difficulty give too few teacher disagreements for this test. It needs harder prompts, where teachers make different mistakes.
- The answer extraction was spot-checked on one prompt only (`p027`, where a fraction written as `\frac38` was first misread and the rule was fixed); other slips may remain.

## Mean behaviour profiles (raw units)

| Model | Answers | word count | sentence count | list or step items | equations | verification or alternative check | restates the question | answer first |
|---|---|---|---|---|---|---|---|---|
| teacher large | 46 | 94 | 4 | 4 | 6 | 24% | 0% | 2% |
| teacher beam | 49 | 45 | 3 | 1 | 4 | 2% | 2% | 4% |
| teacher inkling | 48 | 68 | 5 | 4 | 5 | 4% | 0% | 2% |
| teacher muse | 48 | 98 | 5 | 4 | 9 | 23% | 2% | 9% |
| teacher ergo | 49 | 55 | 6 | 3 | 4 | 2% | 0% | 5% |
| teacher maverick | 50 | 206 | 14 | 7 | 9 | 10% | 86% | 6% |
| teacher large3 | 50 | 273 | 12 | 9 | 12 | 26% | 64% | 7% |
| teacher nemotron | 47 | 100 | 7 | 4 | 6 | 19% | 4% | 9% |
| d3b3835d | 50 | 112 | 7 | 4 | 6 | 8% | 28% | 5% |
| fc7a68f0 | 50 | 108 | 6 | 6 | 6 | 10% | 20% | 5% |
| 397bf05a | 47 | 71 | 4 | 3 | 5 | 4% | 17% | 2% |
| 5ea7dcfd | 34 | 73 | 4 | 5 | 4 | 0% | 3% | 3% |
| d0f25bd6 | 50 | 191 | 12 | 7 | 8 | 16% | 98% | 4% |
| 378bfb1c | 50 | 173 | 12 | 8 | 8 | 12% | 100% | 4% |
| base_gemma | 50 | 131 | 8 | 5 | 6 | 8% | 70% | 2% |
| base_gptoss | 48 | 109 | 6 | 6 | 7 | 2% | 0% | 5% |
| base_gemma12b | 50 | 172 | 10 | 6 | 7 | 10% | 98% | 4% |

- Question restating is a base habit, not a teacher habit: 70% for `base_gemma`, 98% for `base_gemma12b`, 0% for `base_gptoss`, and near 0% for six of the eight teachers.
- Answer first is rare for every model (under 10%), so it carries almost no information here.

## Pending

- `gen_topic/` is regenerating `d3b3835d`, `fc7a68f0`, `base_gemma` and `base_gptoss` with the 800-token limit; those files were empty or partial when this ran. Rerunning on them would remove most cut-offs for the Gemma 4 31B pair.

Raw numbers: `vector_math/bases/behaviour_math.json`. Scripts: `vector_math/bases/behaviour_math.py`, `write_behaviour_md.py`.
