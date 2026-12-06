Bootstrap: 1000 resamples over prompts, seed 0; intervals are 2.5–97.5 percentiles. Features after removing constant ones: unigram 2000, pos3 2000.

## Reasoning-prompt answers per model

| model | answers | ok | empty | refused | hit token limit | with thinking text | mean words kept (max 250) |
|---|---|---|---|---|---|---|---|
| 378bfb1c | 50 | 50 | 0 | 0 | 14 | 0 | 203 |
| 397bf05a | 50 | 37 | 13 | 0 | 3 | 50 | 44 |
| 5ea7dcfd | 50 | 26 | 24 | 0 | 7 | 50 | 48 |
| base_gemma | 50 | 50 | 0 | 0 | 12 | 0 | 163 |
| base_gemma12 | 50 | 50 | 0 | 0 | 15 | 0 | 186 |
| base_gptoss | 50 | 41 | 9 | 0 | 10 | 50 | 136 |
| d0f25bd6 | 50 | 50 | 0 | 0 | 14 | 0 | 212 |
| d3b3835d | 50 | 50 | 0 | 0 | 13 | 0 | 169 |
| fc7a68f0 | 50 | 50 | 0 | 0 | 15 | 0 | 170 |
| teacher_beam | 50 | 46 | 4 | 0 | 4 | 50 | 62 |
| teacher_ergo | 50 | 41 | 9 | 0 | 9 | 50 | 49 |
| teacher_inkling | 50 | 46 | 4 | 0 | 5 | 50 | 71 |
| teacher_large | 50 | 36 | 14 | 0 | 17 | 50 | 98 |
| teacher_large3 | 50 | 50 | 0 | 0 | 4 | 0 | 211 |
| teacher_maverick | 50 | 50 | 0 | 0 | 0 | 0 | 224 |
| teacher_muse | 50 | 47 | 3 | 0 | 3 | 50 | 132 |
| teacher_nemotron | 50 | 44 | 6 | 0 | 6 | 50 | 126 |

## Prompts kept per group

| group | base | kept of 50 | models with unusable answers (count of prompts) |
|---|---|---|---|
| gemma31 | google/gemma-4-31B-it | 34 | teacher_large:empty 14; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |
| gemma12 | google/gemma-4-12B-it | 34 | teacher_large:empty 14; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |
| gptoss | openai/gpt-oss-20b | 16 | 5ea7dcfd:empty 24; teacher_large:empty 14; 397bf05a:empty 13; base_gptoss:empty 9; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |

## All six students, all prompts kept in each group

| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | cosine with teacher [95% CI] | bootstrap P(top 2) | bootstrap P(rank 1) | shared-direction coefficient [95% CI] | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | google/gemma-4-31B-it | large | unigram | 34 | 1 | PASS | yes | 0.122 [0.014, 0.222] | 88% | 72% | 0.686 [0.627, 0.803] | large 0.12 > nemotron 0.05 > maverick 0.04 > muse 0.02 > large3 -0.01 > inkling -0.04 > beam -0.05 > ergo -0.11 |
| d3b3835d | google/gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 0.208 [0.088, 0.257] | 100% | 86% | 0.676 [0.663, 0.811] | large 0.21 > nemotron 0.14 > muse 0.03 > large3 -0.00 > maverick -0.04 > inkling -0.08 > beam -0.08 > ergo -0.13 |
| fc7a68f0 | google/gemma-4-31B-it | large | unigram | 34 | 2 | PASS | no | 0.038 [-0.055, 0.138] | 40% | 20% | 0.831 [0.754, 0.902] | beam 0.05 > large 0.04 > large3 0.03 > maverick 0.01 > inkling 0.00 > nemotron -0.00 > muse -0.01 > ergo -0.10 |
| fc7a68f0 | google/gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 0.159 [0.032, 0.208] | 86% | 66% | 0.798 [0.741, 0.877] | large 0.16 > nemotron 0.12 > muse 0.03 > large3 0.03 > maverick -0.02 > beam -0.04 > inkling -0.10 > ergo -0.14 |
| d0f25bd6 | google/gemma-4-12B-it | muse | unigram | 34 | 5 | FAIL | no | -0.090 [-0.137, -0.004] | 0% | 0% | 0.605 [0.540, 0.733] | maverick 0.47 > large3 0.15 > large -0.05 > nemotron -0.06 > muse -0.09 > ergo -0.10 > beam -0.15 > inkling -0.17 |
| d0f25bd6 | google/gemma-4-12B-it | muse | pos3 | 34 | 3 | FAIL | no | -0.023 [-0.085, 0.032] | 0% | 0% | 0.730 [0.667, 0.846] | maverick 0.46 > large3 0.15 > muse -0.02 > large -0.05 > nemotron -0.10 > ergo -0.13 > beam -0.15 > inkling -0.17 |
| 378bfb1c | google/gemma-4-12B-it | beam | unigram | 34 | 4 | FAIL | no | -0.078 [-0.147, 0.026] | 0% | 0% | 0.680 [0.611, 0.794] | maverick 0.40 > large3 0.14 > ergo -0.06 > beam -0.08 > nemotron -0.10 > large -0.11 > muse -0.11 > inkling -0.11 |
| 378bfb1c | google/gemma-4-12B-it | beam | pos3 | 34 | 7 | FAIL | no | -0.148 [-0.178, -0.061] | 0% | 0% | 0.724 [0.661, 0.848] | maverick 0.53 > large3 0.15 > muse -0.06 > ergo -0.10 > large -0.11 > inkling -0.13 > beam -0.15 > nemotron -0.15 |
| 397bf05a | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.855 [0.668, 0.977] | beam 0.12 > ergo 0.09 > inkling 0.01 > maverick -0.00 > large3 -0.02 > nemotron -0.07 > large -0.07 > muse -0.09 |
| 397bf05a | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.855 [0.737, 0.964] | maverick 0.14 > large3 0.05 > inkling 0.00 > nemotron -0.01 > muse -0.04 > large -0.04 > ergo -0.06 > beam -0.07 |
| 5ea7dcfd | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.814 [0.632, 1.015] | beam 0.13 > ergo 0.11 > large3 0.06 > inkling 0.01 > maverick -0.04 > nemotron -0.08 > large -0.10 > muse -0.11 |
| 5ea7dcfd | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.836 [0.718, 0.969] | maverick 0.15 > large3 0.11 > nemotron 0.01 > beam -0.01 > inkling -0.03 > muse -0.05 > large -0.10 > ergo -0.11 |

## All six students, restricted to the 16 prompts kept in every group

| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | cosine with teacher [95% CI] | bootstrap P(top 2) | bootstrap P(rank 1) | shared-direction coefficient [95% CI] | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | google/gemma-4-31B-it | large | unigram | 16 | 2 | PASS | no | 0.107 [-0.058, 0.260] | 76% | 43% | 0.680 [0.556, 0.793] | nemotron 0.11 > large 0.11 > large3 0.05 > maverick -0.02 > muse -0.04 > inkling -0.04 > beam -0.05 > ergo -0.09 |
| d3b3835d | google/gemma-4-31B-it | large | pos3 | 16 | 1 | PASS | yes | 0.140 [0.013, 0.234] | 79% | 48% | 0.729 [0.691, 0.843] | large 0.14 > nemotron 0.13 > large3 0.05 > muse 0.02 > maverick -0.02 > beam -0.06 > inkling -0.11 > ergo -0.13 |
| fc7a68f0 | google/gemma-4-31B-it | large | unigram | 16 | 4 | FAIL | no | -0.005 [-0.137, 0.149] | 28% | 12% | 0.818 [0.662, 0.980] | inkling 0.06 > large3 0.03 > beam 0.03 > large -0.00 > muse -0.02 > maverick -0.03 > nemotron -0.04 > ergo -0.04 |
| fc7a68f0 | google/gemma-4-31B-it | large | pos3 | 16 | 3 | FAIL | no | 0.077 [-0.055, 0.182] | 40% | 22% | 0.765 [0.671, 0.880] | nemotron 0.12 > large3 0.09 > large 0.08 > muse 0.05 > maverick 0.03 > beam -0.10 > inkling -0.11 > ergo -0.14 |
| d0f25bd6 | google/gemma-4-12B-it | muse | unigram | 16 | 6 | FAIL | no | -0.049 [-0.149, 0.047] | 0% | 0% | 0.654 [0.513, 0.848] | maverick 0.38 > large3 0.10 > nemotron 0.02 > ergo -0.03 > large -0.04 > muse -0.05 > beam -0.18 > inkling -0.22 |
| d0f25bd6 | google/gemma-4-12B-it | muse | pos3 | 16 | 5 | FAIL | no | -0.031 [-0.101, 0.060] | 2% | 0% | 0.727 [0.618, 0.925] | maverick 0.43 > large3 0.13 > large -0.02 > nemotron -0.02 > muse -0.03 > inkling -0.18 > beam -0.18 > ergo -0.19 |
| 378bfb1c | google/gemma-4-12B-it | beam | unigram | 16 | 5 | FAIL | no | -0.070 [-0.165, 0.076] | 2% | 1% | 0.664 [0.573, 0.814] | maverick 0.35 > large3 0.09 > ergo 0.00 > nemotron -0.03 > beam -0.07 > muse -0.09 > large -0.12 > inkling -0.17 |
| 378bfb1c | google/gemma-4-12B-it | beam | pos3 | 16 | 7 | FAIL | no | -0.161 [-0.202, -0.070] | 0% | 0% | 0.706 [0.593, 0.900] | maverick 0.52 > large3 0.14 > nemotron -0.07 > muse -0.07 > large -0.10 > inkling -0.15 > beam -0.16 > ergo -0.18 |
| 397bf05a | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.855 [0.681, 0.979] | beam 0.12 > ergo 0.09 > inkling 0.01 > maverick -0.00 > large3 -0.02 > nemotron -0.07 > large -0.07 > muse -0.09 |
| 397bf05a | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.855 [0.738, 0.962] | maverick 0.14 > large3 0.05 > inkling 0.00 > nemotron -0.01 > muse -0.04 > large -0.04 > ergo -0.06 > beam -0.07 |
| 5ea7dcfd | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.814 [0.640, 1.011] | beam 0.13 > ergo 0.11 > large3 0.06 > inkling 0.01 > maverick -0.04 > nemotron -0.08 > large -0.10 > muse -0.11 |
| 5ea7dcfd | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.836 [0.727, 0.974] | maverick 0.15 > large3 0.11 > nemotron 0.01 > beam -0.01 > inkling -0.03 > muse -0.05 > large -0.10 > ergo -0.11 |

## Twin agreement within each group

| group | students | feature set | n | cosine of full arrows [95% CI] | cosine of residuals [95% CI] | coefficient difference first − second, 95% CI |
|---|---|---|---|---|---|---|
| gemma31 | d3b3835d, fc7a68f0 | unigram | 34 | 0.643 [0.519, 0.703] | 0.357 [0.197, 0.426] | [-0.194, -0.042] |
| gemma31 | d3b3835d, fc7a68f0 | pos3 | 34 | 0.605 [0.511, 0.648] | 0.350 [0.198, 0.428] | [-0.167, 0.012] |
| gemma12 | d0f25bd6, 378bfb1c | unigram | 34 | 0.707 [0.572, 0.746] | 0.589 [0.405, 0.645] | [-0.179, 0.085] |
| gemma12 | d0f25bd6, 378bfb1c | pos3 | 34 | 0.719 [0.593, 0.754] | 0.591 [0.402, 0.607] | [-0.081, 0.138] |
| gptoss | 397bf05a, 5ea7dcfd | unigram | 16 | 0.669 [0.546, 0.772] | 0.455 [0.238, 0.605] | [-0.138, 0.169] |
| gptoss | 397bf05a, 5ea7dcfd | pos3 | 16 | 0.656 [0.450, 0.809] | 0.484 [0.197, 0.710] | [-0.077, 0.110] |
