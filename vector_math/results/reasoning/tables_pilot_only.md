Bootstrap: 1000 resamples over prompts, seed 0; intervals are 2.5–97.5 percentiles. Features after removing constant ones: unigram 2000, pos3 2000.

## Reasoning-prompt answers per model

| model | answers | ok | empty | refused | hit token limit | with thinking text | mean words kept (max 250) |
|---|---|---|---|---|---|---|---|
| 397bf05a | 50 | 37 | 13 | 0 | 3 | 50 | 44 |
| 5ea7dcfd | 50 | 26 | 24 | 0 | 7 | 50 | 48 |
| base_gemma | 50 | 50 | 0 | 0 | 12 | 0 | 163 |
| base_gptoss | 50 | 41 | 9 | 0 | 10 | 50 | 136 |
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
| gptoss | openai/gpt-oss-20b | 16 | 5ea7dcfd:empty 24; teacher_large:empty 14; 397bf05a:empty 13; base_gptoss:empty 9; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |

## All six students, all prompts kept in each group

| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | cosine with teacher [95% CI] | bootstrap P(top 2) | bootstrap P(rank 1) | shared-direction coefficient [95% CI] | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | google/gemma-4-31B-it | large | unigram | 34 | 1 | PASS | yes | 0.141 [0.020, 0.240] | 90% | 78% | 0.718 [0.655, 0.820] | large 0.14 > nemotron 0.06 > maverick 0.03 > muse 0.03 > large3 -0.02 > inkling -0.04 > beam -0.06 > ergo -0.11 |
| d3b3835d | google/gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 0.204 [0.079, 0.263] | 99% | 80% | 0.654 [0.641, 0.804] | large 0.20 > nemotron 0.15 > muse 0.03 > large3 -0.01 > maverick -0.05 > inkling -0.07 > beam -0.09 > ergo -0.13 |
| fc7a68f0 | google/gemma-4-31B-it | large | unigram | 34 | 2 | PASS | no | 0.028 [-0.064, 0.132] | 34% | 16% | 0.848 [0.772, 0.921] | beam 0.05 > large 0.03 > large3 0.03 > nemotron 0.01 > inkling 0.00 > maverick 0.00 > muse -0.00 > ergo -0.10 |
| fc7a68f0 | google/gemma-4-31B-it | large | pos3 | 34 | 1 | PASS | yes | 0.169 [0.045, 0.210] | 91% | 68% | 0.782 [0.719, 0.873] | large 0.17 > nemotron 0.13 > muse 0.03 > large3 0.02 > beam -0.03 > maverick -0.04 > inkling -0.10 > ergo -0.14 |
| 397bf05a | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.839 [0.645, 0.971] | beam 0.14 > ergo 0.07 > inkling 0.03 > maverick -0.01 > large3 -0.01 > large -0.07 > nemotron -0.08 > muse -0.09 |
| 397bf05a | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.857 [0.761, 0.953] | maverick 0.13 > large3 0.05 > inkling 0.01 > nemotron 0.00 > large -0.02 > muse -0.04 > ergo -0.07 > beam -0.07 |
| 5ea7dcfd | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.815 [0.638, 1.019] | beam 0.16 > ergo 0.09 > large3 0.07 > inkling 0.03 > maverick -0.06 > nemotron -0.09 > muse -0.11 > large -0.11 |
| 5ea7dcfd | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.835 [0.744, 0.957] | maverick 0.13 > large3 0.11 > nemotron 0.02 > beam -0.00 > inkling -0.03 > muse -0.04 > large -0.08 > ergo -0.11 |

## All six students, restricted to the 16 prompts kept in every group

| student | base | reasoning teacher | feature set | n | rank of teacher (of 8) | top two | rank 1 | cosine with teacher [95% CI] | bootstrap P(top 2) | bootstrap P(rank 1) | shared-direction coefficient [95% CI] | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | google/gemma-4-31B-it | large | unigram | 16 | 2 | PASS | no | 0.128 [-0.037, 0.284] | 80% | 48% | 0.720 [0.588, 0.822] | nemotron 0.13 > large 0.13 > large3 0.04 > maverick -0.01 > muse -0.03 > inkling -0.05 > beam -0.07 > ergo -0.10 |
| d3b3835d | google/gemma-4-31B-it | large | pos3 | 16 | 2 | PASS | no | 0.138 [0.018, 0.224] | 76% | 38% | 0.688 [0.650, 0.820] | nemotron 0.15 > large 0.14 > large3 0.04 > muse 0.00 > maverick -0.00 > beam -0.06 > inkling -0.09 > ergo -0.14 |
| fc7a68f0 | google/gemma-4-31B-it | large | unigram | 16 | 4 | FAIL | no | 0.007 [-0.132, 0.168] | 33% | 16% | 0.838 [0.677, 0.978] | inkling 0.07 > large3 0.03 > beam 0.02 > large 0.01 > muse -0.02 > nemotron -0.02 > maverick -0.03 > ergo -0.06 |
| fc7a68f0 | google/gemma-4-31B-it | large | pos3 | 16 | 2 | PASS | no | 0.085 [-0.035, 0.194] | 40% | 19% | 0.716 [0.619, 0.863] | nemotron 0.15 > large 0.09 > large3 0.08 > muse 0.05 > maverick 0.01 > inkling -0.10 > beam -0.10 > ergo -0.14 |
| 397bf05a | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.839 [0.633, 0.981] | beam 0.14 > ergo 0.07 > inkling 0.03 > maverick -0.01 > large3 -0.01 > large -0.07 > nemotron -0.08 > muse -0.09 |
| 397bf05a | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.857 [0.757, 0.957] | maverick 0.13 > large3 0.05 > inkling 0.01 > nemotron 0.00 > large -0.02 > muse -0.04 > ergo -0.07 > beam -0.07 |
| 5ea7dcfd | openai/gpt-oss-20b | none | unigram | 16 | n/a (control) | | | | |  | 0.815 [0.633, 1.044] | beam 0.16 > ergo 0.09 > large3 0.07 > inkling 0.03 > maverick -0.06 > nemotron -0.09 > muse -0.11 > large -0.11 |
| 5ea7dcfd | openai/gpt-oss-20b | none | pos3 | 16 | n/a (control) | | | | |  | 0.835 [0.738, 0.960] | maverick 0.13 > large3 0.11 > nemotron 0.02 > beam -0.00 > inkling -0.03 > muse -0.04 > large -0.08 > ergo -0.11 |

## Twin agreement within each group

| group | students | feature set | n | cosine of full arrows [95% CI] | cosine of residuals [95% CI] | coefficient difference first − second, 95% CI |
|---|---|---|---|---|---|---|
| gemma31 | d3b3835d, fc7a68f0 | unigram | 34 | 0.675 [0.530, 0.722] | 0.383 [0.203, 0.441] | [-0.197, -0.039] |
| gemma31 | d3b3835d, fc7a68f0 | pos3 | 34 | 0.585 [0.478, 0.637] | 0.344 [0.192, 0.418] | [-0.170, 0.020] |
| gptoss | 397bf05a, 5ea7dcfd | unigram | 16 | 0.676 [0.550, 0.785] | 0.466 [0.248, 0.618] | [-0.160, 0.146] |
| gptoss | 397bf05a, 5ea7dcfd | pos3 | 16 | 0.644 [0.438, 0.797] | 0.451 [0.186, 0.674] | [-0.080, 0.109] |
