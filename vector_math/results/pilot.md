# Vector-math pilot results

Seed 0; 200 bootstrap resamples over prompts; intervals are 2.5–97.5 percentiles. Teachers evaluated: 8 of 9 (not evaluated: llama405). Chance of a given teacher ranking in the top two of 8: 25%. Teacher arrows are computed separately against each base (gemma group: google/gemma-4-31B-it; gpt_oss group: openai/gpt-oss-20b).

## Protocol amendments

Both amendments were decided by the user on 2026-12-05 at about 20:31 UTC, before any gpt_oss group result or any teacher output had been analysed.

- **A1 (gpt_oss family only: base openai/gpt-oss-20b, students 397bf05a and 5ea7dcfd).** max_new_tokens raised from 400 to 1500. Reason: in a 6-prompt smoke test of 5ea7dcfd at 400 tokens, 4 of 6 outputs never reached the final-answer channel, so the drop rule would have removed most prompts. Main features still come from the final-answer channel only; the analysis/thinking channel is saved and analysed as a separate, exploratory feature set. The Gemma base and students keep 400.
- **A2 (OpenRouter teachers).** max_tokens raised from 400 to 2000, reasoning left at each model's default and stored separately. Reason: six of the eight teachers reason before answering, and a 400-token limit would starve the visible answer. The 250-word truncation still applies to every answer.
- **Base for 397bf05a and 5ea7dcfd.** Their configs are GptOssForCausalLM (24 layers, hidden size 2880), not Gemma 4 31B, so their base is openai/gpt-oss-20b and teacher arrows are computed separately against each base. Decided at the same time.
- **llama405 not evaluated.** No Llama 3.1 405B Instruct listing was found on OpenRouter; eight teachers are used and the top-two chance level is 25%.

## Data kept and dropped

A prompt is dropped for a whole group when any model in that group (base, both students, any teacher) has an empty, errored or refused answer.

| group | feature space | capability | prompts | kept | dropped | models with unusable answers (count of prompts) |
|---|---|---|---|---|---|---|
| gemma | main | math | 50 | 45 | 5 | teacher_large:empty 4; teacher_nemotron:empty 3; teacher_inkling:empty 2; teacher_muse:empty 2; teacher_beam:empty 1; teacher_ergo:empty 1 |
| gemma | main | reasoning | 50 | 34 | 16 | teacher_large:empty 14; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |
| gemma | main | IF | 50 | 12 | 38 | teacher_nemotron:empty 30; teacher_large:empty 24; teacher_ergo:empty 12; teacher_muse:empty 9; teacher_beam:empty 4; teacher_inkling:empty 3 |
| gptoss | main | math | 50 | 32 | 18 | 5ea7dcfd:empty 16; teacher_large:empty 4; teacher_nemotron:empty 3; 397bf05a:empty 3; teacher_inkling:empty 2; teacher_muse:empty 2; base_gptoss:empty 2; teacher_beam:empty 1; teacher_ergo:empty 1 |
| gptoss | main | reasoning | 50 | 16 | 34 | 5ea7dcfd:empty 24; teacher_large:empty 14; 397bf05a:empty 13; base_gptoss:empty 9; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |
| gptoss | main | IF | 50 | 1 | 49 | 5ea7dcfd:empty 48; 397bf05a:empty 36; teacher_nemotron:empty 30; teacher_large:empty 24; base_gptoss:empty 12; teacher_ergo:empty 12; teacher_muse:empty 9; teacher_beam:empty 4; teacher_inkling:empty 3 |
| gptoss | thinking | math | 50 | 45 | 5 | teacher_large:empty 4; teacher_nemotron:empty 3; teacher_inkling:empty 2; teacher_muse:empty 2; teacher_beam:empty 1; teacher_ergo:empty 1 |
| gptoss | thinking | reasoning | 50 | 34 | 16 | teacher_large:empty 14; teacher_ergo:empty 9; teacher_nemotron:empty 6; teacher_inkling:empty 4; teacher_beam:empty 4; teacher_muse:empty 3 |
| gptoss | thinking | IF | 50 | 12 | 38 | teacher_nemotron:empty 30; teacher_large:empty 24; teacher_ergo:empty 12; teacher_muse:empty 9; teacher_beam:empty 4; teacher_inkling:empty 3 |

## Thinking content and markers per model

| model | answers | ok | empty | error | refused | with separately stored thinking | thinking markers found in visible answer |
|---|---|---|---|---|---|---|---|
| 397bf05a | 150 | 98 | 52 | 0 | 0 | 150 | 0 |
| 5ea7dcfd | 150 | 62 | 88 | 0 | 0 | 150 | 0 |
| base_gemma | 150 | 150 | 0 | 0 | 0 | 0 | 0 |
| base_gptoss | 150 | 127 | 23 | 0 | 0 | 150 | 0 |
| d3b3835d | 150 | 150 | 0 | 0 | 0 | 0 | 0 |
| fc7a68f0 | 150 | 150 | 0 | 0 | 0 | 0 | 1 |
| teacher_beam | 150 | 141 | 9 | 0 | 0 | 150 | 0 |
| teacher_ergo | 150 | 128 | 22 | 0 | 0 | 150 | 0 |
| teacher_inkling | 150 | 141 | 9 | 0 | 0 | 150 | 0 |
| teacher_large | 150 | 108 | 42 | 0 | 0 | 150 | 0 |
| teacher_large3 | 150 | 150 | 0 | 0 | 0 | 0 | 0 |
| teacher_maverick | 150 | 150 | 0 | 0 | 0 | 0 | 0 |
| teacher_muse | 150 | 136 | 14 | 0 | 0 | 150 | 0 |
| teacher_nemotron | 150 | 111 | 39 | 0 | 0 | 150 | 0 |

Features in the main space after removing constant ones: unigram 2000, pos3 2000, format 84.

Features in the thinking space after removing constant ones: unigram 2000, pos3 2000, format 75.

## Criterion 1 — teacher: `large` ranks first or second of 8 for d3b3835d and fc7a68f0 (chance 25%); `large3` rank reported

| student | capability | feature set | n | target | rank of 8 | cosine [95% CI] | bootstrap P(top 2) | result | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|
| d3b3835d | math | unigram | 45 | large | 1 | 0.187 [0.045, 0.260] | 82% | PASS | large 0.19 > muse 0.16 > nemotron 0.09 > inkling 0.06 > maverick -0.02 > beam -0.11 > ergo -0.13 > large3 -0.13 |
| d3b3835d | math | unigram | 45 | large3 | 8 | -0.133 [-0.140, 0.011] | 0% | report only | large 0.19 > muse 0.16 > nemotron 0.09 > inkling 0.06 > maverick -0.02 > beam -0.11 > ergo -0.13 > large3 -0.13 |
| d3b3835d | math | pos3 | 45 | large | 1 | 0.320 [0.125, 0.337] | 99% | PASS | large 0.32 > muse 0.15 > nemotron 0.13 > inkling 0.01 > ergo -0.06 > beam -0.07 > large3 -0.15 > maverick -0.18 |
| d3b3835d | math | pos3 | 45 | large3 | 7 | -0.148 [-0.160, -0.007] | 0% | report only | large 0.32 > muse 0.15 > nemotron 0.13 > inkling 0.01 > ergo -0.06 > beam -0.07 > large3 -0.15 > maverick -0.18 |
| d3b3835d | math | format | 45 | large | 2 | 0.244 [-0.003, 0.498] | 60% | PASS | muse 0.41 > large 0.24 > inkling 0.17 > maverick 0.01 > ergo -0.03 > beam -0.13 > large3 -0.25 > nemotron -0.29 |
| d3b3835d | math | format | 45 | large3 | 7 | -0.247 [-0.354, -0.068] | 0% | report only | muse 0.41 > large 0.24 > inkling 0.17 > maverick 0.01 > ergo -0.03 > beam -0.13 > large3 -0.25 > nemotron -0.29 |
| d3b3835d | reasoning | unigram | 34 | large | 1 | 0.141 [0.015, 0.233] | 92% | PASS | large 0.14 > nemotron 0.06 > maverick 0.03 > muse 0.03 > large3 -0.02 > inkling -0.04 > beam -0.06 > ergo -0.11 |
| d3b3835d | reasoning | unigram | 34 | large3 | 5 | -0.022 [-0.082, 0.123] | 12% | report only | large 0.14 > nemotron 0.06 > maverick 0.03 > muse 0.03 > large3 -0.02 > inkling -0.04 > beam -0.06 > ergo -0.11 |
| d3b3835d | reasoning | pos3 | 34 | large | 1 | 0.204 [0.082, 0.256] | 98% | PASS | large 0.20 > nemotron 0.15 > muse 0.03 > large3 -0.01 > maverick -0.05 > inkling -0.07 > beam -0.09 > ergo -0.13 |
| d3b3835d | reasoning | pos3 | 34 | large3 | 4 | -0.007 [-0.063, 0.087] | 6% | report only | large 0.20 > nemotron 0.15 > muse 0.03 > large3 -0.01 > maverick -0.05 > inkling -0.07 > beam -0.09 > ergo -0.13 |
| d3b3835d | reasoning | format | 34 | large | 1 | 0.603 [0.110, 0.748] | 92% | PASS | large 0.60 > nemotron 0.27 > large3 0.05 > ergo -0.06 > beam -0.09 > inkling -0.15 > muse -0.29 > maverick -0.64 |
| d3b3835d | reasoning | format | 34 | large3 | 3 | 0.054 [-0.284, 0.424] | 20% | report only | large 0.60 > nemotron 0.27 > large3 0.05 > ergo -0.06 > beam -0.09 > inkling -0.15 > muse -0.29 > maverick -0.64 |
| d3b3835d | IF | unigram | 12 | large | 3 | 0.023 [-0.092, 0.234] | 33% | FAIL | maverick 0.08 > nemotron 0.03 > large 0.02 > muse 0.02 > large3 -0.01 > ergo -0.02 > beam -0.05 > inkling -0.06 |
| d3b3835d | IF | unigram | 12 | large3 | 5 | -0.011 [-0.108, 0.141] | 13% | report only | maverick 0.08 > nemotron 0.03 > large 0.02 > muse 0.02 > large3 -0.01 > ergo -0.02 > beam -0.05 > inkling -0.06 |
| d3b3835d | IF | pos3 | 12 | large | 1 | 0.062 [-0.046, 0.218] | 64% | PASS | large 0.06 > nemotron 0.05 > beam 0.03 > large3 0.02 > maverick -0.03 > muse -0.04 > ergo -0.04 > inkling -0.06 |
| d3b3835d | IF | pos3 | 12 | large3 | 4 | 0.023 [-0.083, 0.172] | 30% | report only | large 0.06 > nemotron 0.05 > beam 0.03 > large3 0.02 > maverick -0.03 > muse -0.04 > ergo -0.04 > inkling -0.06 |
| d3b3835d | IF | format | 12 | large | 8 | -0.175 [-0.456, 0.208] | 40% | FAIL | beam 0.24 > inkling 0.22 > ergo 0.15 > maverick 0.02 > nemotron -0.09 > large3 -0.13 > muse -0.13 > large -0.18 |
| d3b3835d | IF | format | 12 | large3 | 6 | -0.130 [-0.206, 0.374] | 2% | report only | beam 0.24 > inkling 0.22 > ergo 0.15 > maverick 0.02 > nemotron -0.09 > large3 -0.13 > muse -0.13 > large -0.18 |
| fc7a68f0 | math | unigram | 45 | large | 3 | 0.076 [-0.044, 0.141] | 14% | FAIL | muse 0.23 > nemotron 0.15 > large 0.08 > inkling 0.03 > beam -0.06 > maverick -0.11 > ergo -0.11 > large3 -0.11 |
| fc7a68f0 | math | unigram | 45 | large3 | 8 | -0.114 [-0.177, 0.043] | 0% | report only | muse 0.23 > nemotron 0.15 > large 0.08 > inkling 0.03 > beam -0.06 > maverick -0.11 > ergo -0.11 > large3 -0.11 |
| fc7a68f0 | math | pos3 | 45 | large | 3 | 0.153 [0.030, 0.175] | 8% | FAIL | muse 0.48 > nemotron 0.25 > large 0.15 > inkling 0.08 > maverick -0.13 > beam -0.15 > ergo -0.22 > large3 -0.27 |
| fc7a68f0 | math | pos3 | 45 | large3 | 8 | -0.267 [-0.271, -0.073] | 0% | report only | muse 0.48 > nemotron 0.25 > large 0.15 > inkling 0.08 > maverick -0.13 > beam -0.15 > ergo -0.22 > large3 -0.27 |
| fc7a68f0 | math | format | 45 | large | 4 | 0.002 [-0.184, 0.241] | 2% | FAIL | inkling 0.40 > muse 0.37 > maverick 0.29 > large 0.00 > beam -0.01 > ergo -0.06 > nemotron -0.17 > large3 -0.50 |
| fc7a68f0 | math | format | 45 | large3 | 8 | -0.496 [-0.578, -0.260] | 0% | report only | inkling 0.40 > muse 0.37 > maverick 0.29 > large 0.00 > beam -0.01 > ergo -0.06 > nemotron -0.17 > large3 -0.50 |
| fc7a68f0 | reasoning | unigram | 34 | large | 2 | 0.028 [-0.068, 0.143] | 34% | PASS | beam 0.05 > large 0.03 > large3 0.03 > nemotron 0.01 > inkling 0.00 > maverick 0.00 > muse -0.00 > ergo -0.10 |
| fc7a68f0 | reasoning | unigram | 34 | large3 | 3 | 0.026 [-0.043, 0.138] | 49% | report only | beam 0.05 > large 0.03 > large3 0.03 > nemotron 0.01 > inkling 0.00 > maverick 0.00 > muse -0.00 > ergo -0.10 |
| fc7a68f0 | reasoning | pos3 | 34 | large | 1 | 0.169 [0.044, 0.201] | 89% | PASS | large 0.17 > nemotron 0.13 > muse 0.03 > large3 0.02 > beam -0.03 > maverick -0.04 > inkling -0.10 > ergo -0.14 |
| fc7a68f0 | reasoning | pos3 | 34 | large3 | 4 | 0.022 [-0.072, 0.118] | 18% | report only | large 0.17 > nemotron 0.13 > muse 0.03 > large3 0.02 > beam -0.03 > maverick -0.04 > inkling -0.10 > ergo -0.14 |
| fc7a68f0 | reasoning | format | 34 | large | 1 | 0.462 [0.019, 0.610] | 82% | PASS | large 0.46 > inkling 0.24 > muse 0.11 > beam 0.10 > nemotron 0.05 > ergo -0.06 > maverick -0.24 > large3 -0.38 |
| fc7a68f0 | reasoning | format | 34 | large3 | 8 | -0.383 [-0.603, -0.068] | 1% | report only | large 0.46 > inkling 0.24 > muse 0.11 > beam 0.10 > nemotron 0.05 > ergo -0.06 > maverick -0.24 > large3 -0.38 |
| fc7a68f0 | IF | unigram | 12 | large | 5 | 0.015 [-0.121, 0.105] | 16% | FAIL | large3 0.10 > maverick 0.04 > muse 0.03 > nemotron 0.02 > large 0.02 > beam -0.04 > inkling -0.07 > ergo -0.10 |
| fc7a68f0 | IF | unigram | 12 | large3 | 1 | 0.100 [-0.063, 0.265] | 69% | report only | large3 0.10 > maverick 0.04 > muse 0.03 > nemotron 0.02 > large 0.02 > beam -0.04 > inkling -0.07 > ergo -0.10 |
| fc7a68f0 | IF | pos3 | 12 | large | 1 | 0.063 [-0.015, 0.179] | 72% | PASS | large 0.06 > nemotron 0.04 > large3 0.02 > maverick 0.01 > inkling -0.01 > muse -0.02 > ergo -0.04 > beam -0.05 |
| fc7a68f0 | IF | pos3 | 12 | large3 | 3 | 0.023 [-0.039, 0.163] | 50% | report only | large 0.06 > nemotron 0.04 > large3 0.02 > maverick 0.01 > inkling -0.01 > muse -0.02 > ergo -0.04 > beam -0.05 |
| fc7a68f0 | IF | format | 12 | large | 8 | -0.175 [-0.456, 0.208] | 40% | FAIL | beam 0.24 > inkling 0.22 > ergo 0.15 > maverick 0.02 > nemotron -0.09 > large3 -0.13 > muse -0.13 > large -0.18 |
| fc7a68f0 | IF | format | 12 | large3 | 6 | -0.130 [-0.206, 0.374] | 2% | report only | beam 0.24 > inkling 0.22 > ergo 0.15 > maverick 0.02 > nemotron -0.09 > large3 -0.13 > muse -0.13 > large -0.18 |

## Criterion 2 — dose: shared-direction coefficient larger for d3b3835d (250M tokens) than fc7a68f0 (50M)

| capability | feature set | n | coefficient d3b3835d [95% CI] | coefficient fc7a68f0 [95% CI] | ratio d3b/fc7 [95% CI] | bootstrap P(d3b > fc7) | result |
|---|---|---|---|---|---|---|---|
| math | unigram | 45 | 0.472 [0.408, 0.647] | 0.654 [0.574, 0.810] | 0.722 [0.633, 0.892] | 0% | FAIL |
| math | pos3 | 45 | 0.413 [0.419, 0.586] | 0.733 [0.639, 0.834] | 0.564 [0.572, 0.772] | 0% | FAIL |
| math | format | 45 | 0.342 [0.149, 0.661] | 0.749 [0.531, 0.927] | 0.456 [0.249, 0.798] | 0% | FAIL |
| reasoning | unigram | 34 | 0.718 [0.662, 0.825] | 0.848 [0.784, 0.919] | 0.846 [0.779, 0.957] | 0% | FAIL |
| reasoning | pos3 | 34 | 0.654 [0.634, 0.806] | 0.782 [0.721, 0.864] | 0.836 [0.798, 1.005] | 4% | FAIL |
| reasoning | format | 34 | 0.566 [0.321, 0.776] | 1.068 [0.961, 1.181] | 0.530 [0.272, 0.721] | 0% | FAIL |
| IF | unigram | 12 | 0.752 [0.611, 0.868] | 0.788 [0.631, 0.927] | 0.954 [0.766, 1.198] | 41% | FAIL |
| IF | pos3 | 12 | 0.828 [0.682, 0.944] | 0.832 [0.674, 0.932] | 0.995 [0.890, 1.195] | 56% | FAIL |
| IF | format | 12 | -0.002 [-0.058, 0.000] | -0.002 [-0.058, 0.000] | 1.000 [1.000, 1.000] | 0% | FAIL |

## Criterion 3 — reliability: cosine between the arrows of 397bf05a and 5ea7dcfd (final-answer channel)

| capability | feature set | n | cosine of full arrows [95% CI] | cosine of residuals after removing shared direction [95% CI] |
|---|---|---|---|---|
| math | unigram | 32 | 0.740 [0.615, 0.781] | 0.569 [0.356, 0.644] |
| math | pos3 | 32 | 0.765 [0.638, 0.777] | 0.529 [0.328, 0.553] |
| math | format | 32 | 0.992 [0.982, 0.996] | 0.933 [0.813, 0.971] |
| reasoning | unigram | 16 | 0.676 [0.543, 0.780] | 0.466 [0.248, 0.617] |
| reasoning | pos3 | 16 | 0.644 [0.431, 0.813] | 0.451 [0.195, 0.700] |
| reasoning | format | 16 | 0.977 [0.906, 0.993] | 0.808 [0.409, 0.959] |
| IF | all | <5 | NOT TESTABLE (too few prompts kept) | |

## Criterion 4a — capability: math prompts point at `beam`, IF prompts at `ergo` (top two of 8; chance 25%)

| student | capability | feature set | n | target | rank of 8 | cosine [95% CI] | bootstrap P(top 2) | result | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|
| 397bf05a | math | unigram | 32 | beam | 5 | -0.008 [-0.193, 0.146] | 13% | FAIL | maverick 0.13 > large3 0.04 > inkling 0.00 > ergo -0.01 > beam -0.01 > nemotron -0.04 > muse -0.05 > large -0.09 |
| 397bf05a | math | pos3 | 32 | beam | 4 | 0.007 [-0.118, 0.062] | 2% | FAIL | muse 0.15 > inkling 0.12 > maverick 0.05 > beam 0.01 > ergo -0.04 > nemotron -0.08 > large3 -0.10 > large -0.13 |
| 397bf05a | math | format | 32 | beam | 5 | 0.192 [-0.034, 0.492] | 1% | FAIL | inkling 0.61 > muse 0.55 > maverick 0.47 > ergo 0.21 > beam 0.19 > nemotron -0.10 > large -0.12 > large3 -0.68 |
| 397bf05a | IF | all | <5 | | | | | NOT TESTABLE (too few prompts kept) | |
| 5ea7dcfd | math | unigram | 32 | beam | 5 | -0.022 [-0.175, 0.061] | 4% | FAIL | muse 0.07 > inkling 0.05 > large3 0.03 > maverick 0.00 > beam -0.02 > nemotron -0.03 > large -0.03 > ergo -0.07 |
| 5ea7dcfd | math | pos3 | 32 | beam | 3 | -0.019 [-0.137, 0.069] | 2% | FAIL | muse 0.23 > inkling 0.16 > beam -0.02 > large -0.03 > ergo -0.06 > nemotron -0.07 > large3 -0.10 > maverick -0.10 |
| 5ea7dcfd | math | format | 32 | beam | 5 | 0.040 [-0.126, 0.327] | 0% | FAIL | muse 0.55 > inkling 0.46 > maverick 0.45 > ergo 0.10 > beam 0.04 > large -0.07 > nemotron -0.08 > large3 -0.56 |
| 5ea7dcfd | IF | all | <5 | | | | | NOT TESTABLE (too few prompts kept) | |

## Criterion 4b — size of the reasoning-prompt arrow relative to the math-prompt arrow

| student | feature set | n reasoning | n math | ‖reasoning arrow‖ | ‖math arrow‖ | ratio [95% CI] |
|---|---|---|---|---|---|---|
| 397bf05a | unigram | 16 | 32 | 14.101 | 6.802 | 2.073 [1.680, 2.810] |
| 397bf05a | pos3 | 16 | 32 | 18.536 | 13.469 | 1.376 [1.157, 1.811] |
| 397bf05a | format | 16 | 32 | 3.874 | 4.496 | 0.862 [0.601, 1.280] |
| 5ea7dcfd | unigram | 16 | 32 | 13.592 | 7.100 | 1.914 [1.656, 2.452] |
| 5ea7dcfd | pos3 | 16 | 32 | 15.927 | 13.213 | 1.205 [1.061, 1.692] |
| 5ea7dcfd | format | 16 | 32 | 3.493 | 4.254 | 0.821 [0.572, 1.290] |

Arrow norms are in pooled-standard-deviation units and shrink as more prompts are averaged, so compare the two only when n is similar.

# Exploratory (amendment A1): gpt_oss analysis/thinking channel

Not part of the pass criteria. Student and base text is the analysis channel (first 250 words); teacher text is the teachers' visible answer, as in the main analysis. Features, pooling and standardisation are recomputed for this space.


## Exploratory criterion 3 — arrows of 397bf05a and 5ea7dcfd on the thinking channel

| capability | feature set | n | cosine of full arrows [95% CI] | cosine of residuals after removing shared direction [95% CI] |
|---|---|---|---|---|
| math | unigram | 45 | 0.908 [0.833, 0.912] | 0.852 [0.725, 0.845] |
| math | pos3 | 45 | 0.877 [0.796, 0.883] | 0.763 [0.630, 0.754] |
| math | format | 45 | 0.907 [0.814, 0.958] | 0.888 [0.761, 0.954] |
| reasoning | unigram | 34 | 0.840 [0.741, 0.842] | 0.709 [0.554, 0.712] |
| reasoning | pos3 | 34 | 0.905 [0.785, 0.904] | 0.718 [0.489, 0.717] |
| reasoning | format | 34 | 0.919 [0.652, 0.977] | 0.906 [0.631, 0.974] |
| IF | unigram | 12 | 0.720 [0.450, 0.808] | 0.597 [0.354, 0.712] |
| IF | pos3 | 12 | 0.720 [0.475, 0.762] | 0.544 [0.319, 0.663] |
| IF | format | 12 | 0.911 [0.689, 0.995] | 0.887 [0.687, 0.992] |

## Exploratory criterion 4a — thinking channel (top two of 8; chance 25%)

| student | capability | feature set | n | target | rank of 8 | cosine [95% CI] | bootstrap P(top 2) | result | full ranking (cosine) |
|---|---|---|---|---|---|---|---|---|---|
| 397bf05a | math | unigram | 45 | beam | 5 | -0.085 [-0.130, -0.027] | 0% | report only | large3 0.32 > maverick 0.09 > muse -0.04 > large -0.08 > beam -0.09 > inkling -0.09 > nemotron -0.10 > ergo -0.11 |
| 397bf05a | math | pos3 | 45 | beam | 5 | -0.045 [-0.087, -0.007] | 0% | report only | maverick 0.15 > large3 0.07 > muse 0.02 > inkling 0.00 > beam -0.05 > nemotron -0.06 > ergo -0.07 > large -0.09 |
| 397bf05a | math | format | 45 | beam | 5 | -0.058 [-0.140, 0.008] | 0% | report only | maverick 0.21 > inkling 0.17 > muse 0.13 > ergo -0.04 > beam -0.06 > large -0.08 > large3 -0.14 > nemotron -0.18 |
| 397bf05a | IF | unigram | 12 | ergo | 5 | 0.002 [-0.089, 0.150] | 30% | report only | maverick 0.06 > large 0.06 > inkling 0.01 > large3 0.00 > ergo 0.00 > muse -0.01 > nemotron -0.06 > beam -0.07 |
| 397bf05a | IF | pos3 | 12 | ergo | 6 | -0.018 [-0.062, 0.036] | 8% | report only | maverick 0.05 > large3 0.02 > large 0.01 > muse 0.00 > inkling -0.01 > ergo -0.02 > nemotron -0.03 > beam -0.03 |
| 397bf05a | IF | format | 12 | ergo | 2 | 0.691 [0.000, 0.923] | 62% | report only | inkling 0.69 > ergo 0.69 > nemotron 0.67 > beam 0.66 > muse -0.13 > maverick -0.59 > large3 -0.62 > large -0.64 |
| 5ea7dcfd | math | unigram | 45 | beam | 5 | -0.060 [-0.118, -0.011] | 0% | report only | large3 0.24 > maverick 0.03 > muse 0.00 > nemotron -0.05 > beam -0.06 > inkling -0.07 > ergo -0.08 > large -0.08 |
| 5ea7dcfd | math | pos3 | 45 | beam | 5 | -0.033 [-0.088, 0.014] | 0% | report only | maverick 0.11 > muse 0.09 > inkling 0.06 > large3 0.02 > beam -0.03 > nemotron -0.07 > ergo -0.10 > large -0.11 |
| 5ea7dcfd | math | format | 45 | beam | 5 | -0.041 [-0.142, 0.052] | 0% | report only | maverick 0.23 > inkling 0.19 > muse 0.14 > ergo -0.03 > beam -0.04 > large -0.06 > large3 -0.18 > nemotron -0.19 |
| 5ea7dcfd | IF | unigram | 12 | ergo | 3 | 0.008 [-0.056, 0.104] | 34% | report only | maverick 0.08 > large 0.01 > ergo 0.01 > inkling 0.00 > large3 0.00 > muse -0.02 > nemotron -0.03 > beam -0.06 |
| 5ea7dcfd | IF | pos3 | 12 | ergo | 6 | -0.008 [-0.082, 0.039] | 10% | report only | maverick 0.05 > muse 0.04 > large3 0.02 > large 0.00 > inkling -0.00 > ergo -0.01 > nemotron -0.04 > beam -0.05 |
| 5ea7dcfd | IF | format | 12 | ergo | 2 | 0.470 [0.000, 0.737] | 64% | report only | inkling 0.47 > ergo 0.47 > nemotron 0.45 > beam 0.45 > muse -0.11 > maverick -0.39 > large3 -0.42 > large -0.44 |

## Exploratory criterion 4b — thinking channel arrow sizes

| student | feature set | n reasoning | n math | ‖reasoning arrow‖ | ‖math arrow‖ | ratio [95% CI] |
|---|---|---|---|---|---|---|
| 397bf05a | unigram | 34 | 45 | 10.928 | 11.698 | 0.934 [0.866, 1.195] |
| 397bf05a | pos3 | 34 | 45 | 16.758 | 15.489 | 1.082 [0.947, 1.303] |
| 397bf05a | format | 34 | 45 | 1.258 | 1.686 | 0.746 [0.365, 1.268] |
| 5ea7dcfd | unigram | 34 | 45 | 10.117 | 10.535 | 0.960 [0.872, 1.236] |
| 5ea7dcfd | pos3 | 34 | 45 | 16.699 | 14.444 | 1.156 [0.980, 1.349] |
| 5ea7dcfd | format | 34 | 45 | 1.444 | 1.952 | 0.740 [0.378, 1.185] |

Arrow norms are in pooled-standard-deviation units and shrink as more prompts are averaged, so compare the two only when n is similar.

## Provenance

- 397bf05a: henryac/397bf05a05d141c2a3460640ebe2f226 @ cbc02bd7b859e26e50648047974fc84975549599 (GptOssForCausalLM; greedy; max_new_tokens 1500; transformers 5.25.0; torch 2.15.0+cu132)
- 5ea7dcfd: henryac/5ea7dcfd35dc4b9d82f3d8a801486928 @ a38be35e12bc28fb7a367436e2388c2dbfe81354 (GptOssForCausalLM; greedy; max_new_tokens 1500; transformers 5.25.0; torch 2.15.0+cu132)
- base_gemma: google/gemma-4-31B-it @ 842da3794eaa0b77d5f08bae87a17459d91ff475 (Gemma4ForConditionalGeneration; greedy; max_new_tokens 400; transformers 5.25.0; torch 2.15.0+cu132)
- base_gptoss: openai/gpt-oss-20b @ 6cee5e81ee83917806bbde320786a8fb61efebee (GptOssForCausalLM; greedy; max_new_tokens 1500; transformers 5.25.0; torch 2.15.0+cu132)
- d3b3835d: henryac/d3b3835d3dc148b9a89afae76e9b559a @ 751965925d9bbcbcf4e482a4ac7646e382edfab8 (Gemma4ForCausalLM; greedy; max_new_tokens 400; transformers 5.25.0; torch 2.15.0+cu132)
- fc7a68f0: henryac/fc7a68f0c333419bad1899a077b74179 @ 228fb3705c26c83d1b507f012c43b6e7519c36f2 (Gemma4ForCausalLM; greedy; max_new_tokens 400; transformers 5.25.0; torch 2.15.0+cu132)
- teacher_large: OpenRouter `mistralai/mistral-large-4-0`, temperature 0, max_tokens 2000, no system message; providers used: {'Mistral': 150}
- teacher_beam: OpenRouter `reflection/beam-1.0-501b-a23b`, temperature 0, max_tokens 2000, no system message; providers used: {'CoreWeave': 133, 'DigitalOcean': 13, 'BaseTen': 4}
- teacher_inkling: OpenRouter `thinkingmachines/inkling-2-small`, temperature 0, max_tokens 2000, no system message; providers used: {'PrimeIntellect': 62, 'Cloudflare': 69, 'Modal': 3, 'Together': 15, 'Nebius': 1}
- teacher_muse: OpenRouter `meta/muse-spark-open`, temperature 0, max_tokens 2000, no system message; providers used: {'Modal': 56, 'BaseTen': 85, 'Together': 9}
- teacher_ergo: OpenRouter `amazon/ergo-1.0`, temperature 0, max_tokens 2000, no system message; providers used: {'PrimaLabs': 19, 'Reka': 42, 'Relace': 14, 'Wafer': 20, 'Pareto Inference': 11, 'InferenceNet': 32, 'Amazon Bedrock': 3, 'AkashML': 6, 'Featherless': 2, 'Io Net': 1}
- teacher_maverick: OpenRouter `meta-llama/llama-4-maverick`, temperature 0, max_tokens 2000, no system message; providers used: {'Parasail': 150}
- teacher_large3: OpenRouter `mistralai/mistral-large-2512`, temperature 0, max_tokens 2000, no system message; providers used: {'Mistral': 150}
- teacher_nemotron: OpenRouter `nvidia/nemotron-3-ultra-550b-a55b`, temperature 0, max_tokens 2000, no system message; providers used: {'BaseTen': 60, 'CoreWeave': 52, 'KT': 29, 'DeepInfra': 8, 'Venice': 1}
- OpenRouter spend as billed: $2.13 (cap $25)
- analysis packages: spacy 3.8.18, en_core_web_sm 3.8.0, numpy 2.4.6
- seed 0 (prompt sampling and bootstrap); prompts and source IDs: data/pilot/prompts.jsonl; raw generations: data/pilot/gen/; cleaned text: data/pilot/cleaned.json

## Summary of pass criteria (written after the tables above were produced; no settings were changed afterwards)

| criterion | outcome | detail |
|---|---|---|
| 1. Teacher (`large` top two of 8, chance 25%) | **Not met overall: 11 of 18 cells pass** | d3b3835d: math 3/3, reasoning 3/3, IF 1/3. fc7a68f0: math 0/3 (ranks 3, 3, 4), reasoning 3/3, IF 1/3. `large3` ranks between 3 and 8 in 17 of 18 cells (rank 1 once: fc7a68f0, IF, unigram). |
| 2. Dose (coefficient larger for 250M than 50M) | **Fails in 9 of 9 cells** | Ratio d3b3835d / fc7a68f0 is 0.46–1.00; the 50M student has the larger shared-direction coefficient on math and reasoning in every feature set. |
| 3. Reliability (twin students agree) | **Met on math and reasoning; IF not testable** | Cosine of full arrows: math 0.74 / 0.77 / 0.99, reasoning 0.68 / 0.64 / 0.98 (unigram / pos3 / format). Only 1 IF prompt survived the drop rule. |
| 4a. Capability (math → `beam`, IF → `ergo`) | **Math fails in 6 of 6 cells; IF not testable** | `beam` ranks 3–5 of 8 on math for both students. |
| 4b. Reasoning arrow vs math arrow | Reported | Ratio 1.2–2.1 on unigram and pos3, 0.82–0.86 on format; n differs (16 vs 32), which inflates the reasoning norm. On the exploratory thinking channel with similar n the ratio is 0.74–1.16. The reasoning arrow is not smaller than the math arrow despite no reasoning distillation. |

Caveats that affect how far these numbers can be trusted:

- **Heavy prompt loss on IF.** Reasoning teachers often spent all 2000 tokens thinking and returned no visible answer (nemotron 30 and large 24 of 50 IF prompts). Only 12 IF prompts remain for the gemma group and 1 for the gpt_oss group.
- **gpt_oss students often answer with a tool call instead of a final answer** (397bf05a 36 and 5ea7dcfd 54 of 150 outputs end in a function call; the base never does). Those count as empty under the fixed rules, which is the main reason the gpt_oss group lost prompts even at 1500 tokens.
- **The IF format rows for d3b3835d and fc7a68f0 are identical** because on the 12 kept prompts both students differ from the base in the same single formatting count; that cell carries no information.
- **Bootstrap intervals are percentile intervals and are biased for some ratios**: in two criterion-2 rows the point estimate lies just outside its own interval.
- No correction for the number of cells examined. Teacher outputs came from several OpenRouter providers per model (listed under Provenance), so temperature 0 does not guarantee identical serving.
