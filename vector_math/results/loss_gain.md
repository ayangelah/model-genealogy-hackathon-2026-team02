# Loss gain per capability, base model as reference

## Pass criteria, written before any loss-gain task finished

Both are evaluated on the six public students (d3b3835d, fc7a68f0, d0f25bd6, 378bfb1c, 397bf05a, 5ea7dcfd) and both are reported.

1. **Centred gain** (fixed first, before any related result was seen). Gain = base loss minus student loss per text, averaged per teacher, minus the mean over the eight teachers within the capability.
   - Math: true teacher ranked first for at least 4 of 6 (large, large, large, beam, beam, beam).
   - Reasoning: true teacher ranked first for at least 3 of 4 (d3b3835d large, fc7a68f0 large, d0f25bd6 muse, 378bfb1c beam).
2. **Relative gain** (added second). Gain divided by the base loss, per text, then averaged per teacher.
   - Math: true teacher ranked first for at least 4 of 6.
   - Reasoning: true teacher ranked first for at least 3 of 4.
   - **This criterion was chosen after seeing a result:** on a teammate's separate math scores for seven public students (six of them the students above, on different prompts), the relative drop ranked the true math teacher first for 5 of 7, against 1 of 7 for the raw drop and 2 of 7 for a double-centred drop. It is therefore not independent of these students on math. It has not been looked at on reasoning.

Control, no pass bar: whether the best reasoning gain of 397bf05a and 5ea7dcfd (no reasoning teacher) is clearly smaller than the other four students'.

## Results

| Criterion | Math: true teacher first (bar 4 of 6) | Reasoning: true teacher first (bar 3 of 4) |
|---|---|---|
| 1. Centred gain | 1 of 6, **not met** | 0 of 4, **not met** |
| 2. Relative gain | 0 of 6, **not met** | 0 of 4, **not met** |

## What the results say

- **Neither criterion is met on either capability.** No probabilities were calibrated and no topic prediction file was written from this run.
- **Math, relative gain:** the true teacher is second for four of six students and never first (top two: 4 of 6). On the teammate's own math texts the same statistic put the true teacher first for 5 of 7 (200 prompts) and 3 of 7 (40 prompts), so it does not carry over to these pilot texts.
- **The same teachers lead whatever the truth.** Centred gain puts `beam` first on math for all four Gemma students and `ergo` or `inkling` first on reasoning; relative gain puts `maverick` first for both Gemma 4 Unified students on math, reasoning and IF. These follow the family, not the teacher.
- **Control:** the two students with no reasoning teacher have a best reasoning gain of about +0.12, against +0.90 to +1.55 for the four taught students, and the intervals do not overlap. **This is not evidence about reasoning teachers:** the controls are the two gpt_oss students, and their gains are just as small on math (about +0.18 at best), where they did have a teacher. The gap is between families.
- **Agentic for gpt_oss is unreliable:** several raw gains are strongly negative (down to -1.0), meaning the students are worse than their base on those teachers' agentic answers; relative values there are dominated by a few texts.
- **Texts differ from the teammate's:** these are the pilot's visible answers (median 40 to 170 words on math, some cut by the generation limit), which are shorter than his.

## Method

- **Texts:** each teacher's visible answer to the pilot prompts in `vector_math/data/pilot/gen/teacher_*.jsonl`; 1,433 non-empty answers (math 387, reasoning 360, IF 318, agentic 368). Empty answers are skipped, including teacher `large`'s 16 agentic answers that were structured tool calls with no text.
- **Loss:** mean next-token cross-entropy of the answer given the prompt, answer placed after the model's generation prompt (gpt_oss: after the final-channel header; Gemma 4: after the empty thinking channel of its generation prompt, as in the teammate's `reference_nll` scoring). Answers cut at 2,048 tokens. bfloat16, batch size 1. The loss function is `nll()` from `src/experiments/reference_nll/score.py`.
- **Gain:** base loss minus student loss, paired by text, averaged per (teacher, capability). **Centred gain:** minus the mean over the eight teachers within the capability. Rankings below use centred gains.
- **Intervals:** 1,000 resamples of prompts within a capability.
- **Bases:** `d3b3835d`, `fc7a68f0` against gemma-4-31B-it; `d0f25bd6`, `378bfb1c` against gemma-4-12B-it; `397bf05a`, `5ea7dcfd` against gpt-oss-20b.
- Script: `src/experiments/vector_math/loss_gain.py` (commit `4d20528`), run through the task queue. Analysis: `vector_math/bases/loss_gain_report.py`, CPU.

Token pairing check (student and base scored identical token ids): `d3b3835d` 0 mismatches, `fc7a68f0` 0 mismatches, `d0f25bd6` 0 mismatches, `378bfb1c` 0 mismatches, `397bf05a` 0 mismatches, `5ea7dcfd` 0 mismatches, `13b7febb` 0 mismatches, `5ba3ff6b` 0 mismatches, `62760775` 0 mismatches, `7bb2dbb1` 0 mismatches, `7bfc4833` 0 mismatches, `9bce30de` 0 mismatches, `9e85d3ec` 0 mismatches, `a39835e0` 0 mismatches, `b38a459a` 0 mismatches, `c6777ca8` 0 mismatches, `d1372712` 0 mismatches, `e1242b3c` 0 mismatches.

## Math

Centred gain, nats per token. Bold = true teacher, ① = ranked first.

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 4 | 0% | **+0.029** | +0.395 ① | +0.217 | -0.113 | +0.268 | -0.359 | -0.206 | -0.232 |
| `fc7a68f0` | Gemma 4 31B | large | 4 | 0% | **-0.030** | +0.427 ① | +0.170 | -0.050 | +0.321 | -0.348 | -0.222 | -0.267 |
| `d0f25bd6` | Gemma 4 Unified | large | 5 | 0% | **-0.081** | +0.274 ① | +0.065 | -0.111 | +0.147 | +0.042 | -0.121 | -0.215 |
| `378bfb1c` | Gemma 4 Unified | beam | 1 | 100% | -0.100 | **+0.297** ① | +0.119 | -0.140 | +0.178 | +0.011 | -0.138 | -0.227 |
| `397bf05a` | gpt_oss | beam | 2 | 44% | +0.049 | **+0.072** | +0.028 | +0.075 ① | +0.018 | -0.083 | -0.169 | +0.011 |
| `5ea7dcfd` | gpt_oss | beam | 2 | 20% | +0.053 | **+0.069** | +0.027 | +0.086 ① | -0.000 | -0.086 | -0.160 | +0.011 |

Relative gain (share of the base loss removed):

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 2 | 8% | **+0.659** | +0.637 | +0.684 ① | +0.467 | +0.583 | +0.289 | +0.471 | +0.424 |
| `fc7a68f0` | Gemma 4 31B | large | 3 | 1% | **+0.686** | +0.719 | +0.720 ① | +0.616 | +0.684 | +0.405 | +0.558 | +0.511 |
| `d0f25bd6` | Gemma 4 Unified | large | 5 | 0% | **+0.489** | +0.539 | +0.499 | +0.420 | +0.489 | +0.694 ① | +0.545 | +0.388 |
| `378bfb1c` | Gemma 4 Unified | beam | 2 | 0% | +0.486 | **+0.576** | +0.567 | +0.413 | +0.532 | +0.686 ① | +0.554 | +0.392 |
| `397bf05a` | gpt_oss | beam | 2 | 30% | +0.242 ① | **+0.227** | +0.187 | +0.205 | +0.154 | +0.007 | -0.146 | +0.176 |
| `5ea7dcfd` | gpt_oss | beam | 2 | 16% | +0.281 ① | **+0.254** | +0.217 | +0.238 | +0.159 | +0.033 | -0.079 | +0.215 |

- Relative gain, true teacher first: 0 of 6 (none). Exact ranks: `d3b3835d` 2, `fc7a68f0` 3, `d0f25bd6` 5, `378bfb1c` 2, `397bf05a` 2, `5ea7dcfd` 2.
- Centred gain, true teacher first: 1 of 6 (`378bfb1c`). Exact ranks: `d3b3835d` 4, `fc7a68f0` 4, `d0f25bd6` 5, `378bfb1c` 1, `397bf05a` 2, `5ea7dcfd` 2.

## Reasoning

Centred gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 4 | 0% | **-0.042** | +0.354 | +0.464 ① | -0.095 | +0.400 | -0.523 | -0.323 | -0.235 |
| `fc7a68f0` | Gemma 4 31B | large | 5 | 0% | **-0.099** | +0.288 | +0.423 | -0.020 | +0.508 ① | -0.449 | -0.366 | -0.284 |
| `d0f25bd6` | Gemma 4 Unified | muse | 5 | 0% | -0.160 | +0.166 | +0.196 | **-0.029** | +0.244 ① | +0.022 | -0.183 | -0.256 |
| `378bfb1c` | Gemma 4 Unified | beam | 3 | 18% | -0.174 | **+0.212** | +0.242 | -0.050 | +0.251 ① | -0.000 | -0.199 | -0.281 |
| `397bf05a` | gpt_oss | none | – | – | -0.012 | +0.011 | +0.028 | +0.030 | +0.070 ① | -0.024 | -0.043 | -0.058 |
| `5ea7dcfd` | gpt_oss | none | – | – | -0.004 | +0.007 | +0.019 | +0.036 | +0.049 ① | -0.019 | -0.035 | -0.054 |

Relative gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 3 | 0% | **+0.550** | +0.601 ① | +0.576 | +0.460 | +0.490 | +0.285 | +0.443 | +0.471 |
| `fc7a68f0` | Gemma 4 31B | large | 3 | 2% | **+0.593** | +0.628 ① | +0.611 | +0.576 | +0.573 | +0.433 | +0.523 | +0.528 |
| `d0f25bd6` | Gemma 4 Unified | muse | 5 | 0% | +0.361 | +0.435 | +0.417 | **+0.402** | +0.400 | +0.574 ① | +0.459 | +0.294 |
| `378bfb1c` | Gemma 4 Unified | beam | 2 | 0% | +0.354 | **+0.463** | +0.448 | +0.394 | +0.408 | +0.560 ① | +0.452 | +0.276 |
| `397bf05a` | gpt_oss | none | – | – | +0.065 | +0.088 ① | +0.053 | +0.054 | +0.061 | +0.031 | +0.023 | +0.000 |
| `5ea7dcfd` | gpt_oss | none | – | – | +0.099 | +0.108 ① | +0.073 | +0.086 | +0.067 | +0.064 | +0.072 | +0.028 |

- Relative gain, true teacher first: 0 of 4 (none). Exact ranks: `d3b3835d` 3, `fc7a68f0` 3, `d0f25bd6` 5, `378bfb1c` 2.
- Centred gain, true teacher first: 0 of 4 (none). Exact ranks: `d3b3835d` 4, `fc7a68f0` 5, `d0f25bd6` 5, `378bfb1c` 3.

### Control: students with no reasoning teacher

| Student | Reasoning teacher | Best raw reasoning gain (95% interval) | Teacher with best gain | Mean raw gain over teachers |
|---|---|---|---|---|
| `d3b3835d` | large | +1.371 (+1.236 to +1.528) | inkling | +0.907 |
| `fc7a68f0` | large | +1.545 (+1.366 to +1.745) | ergo | +1.037 |
| `d0f25bd6` | muse | +0.900 (+0.814 to +0.992) | ergo | +0.656 |
| `378bfb1c` | beam | +0.914 (+0.846 to +1.024) | ergo | +0.663 |
| `397bf05a` | none (control) | +0.117 (+0.077 to +0.182) | ergo | +0.047 |
| `5ea7dcfd` | none (control) | +0.122 (+0.094 to +0.188) | ergo | +0.072 |

- Largest best gain among the controls: +0.122. Smallest best gain among the four taught students: +0.900.
- **The controls are clearly smaller:** their intervals lie entirely below every taught student's.

## IF (no criterion)

Centred gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 5 | 5% | **+0.072** | +0.211 | +0.301 ① | -0.044 | +0.176 | -0.674 | -0.183 | +0.141 |
| `fc7a68f0` | Gemma 4 31B | large | 5 | 1% | **-0.048** | +0.191 | +0.249 ① | -0.068 | +0.249 | -0.541 | -0.221 | +0.190 |
| `d0f25bd6` | Gemma 4 Unified | large, maverick | 6, 2 | 0%, 39% | **-0.072** | +0.069 | -0.002 | -0.102 | +0.004 | **+0.120** | -0.145 | +0.128 ① |
| `378bfb1c` | Gemma 4 Unified | inkling, maverick | 3, 4 | 12%, 7% | -0.143 | +0.101 | **+0.096** | -0.135 | +0.038 | **+0.054** | -0.171 | +0.161 ① |
| `397bf05a` | gpt_oss | ergo | 3 | 10% | +0.016 | +0.078 | +0.000 | +0.035 | **+0.052** | +0.115 ① | -0.047 | -0.250 |
| `5ea7dcfd` | gpt_oss | ergo | 3 | 17% | +0.015 | +0.107 ① | +0.016 | +0.021 | **+0.061** | +0.075 | -0.062 | -0.234 |

Relative gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 1 | 69% | **+0.542** ① | +0.528 | +0.511 | +0.470 | +0.467 | +0.285 | +0.489 | +0.497 |
| `fc7a68f0` | Gemma 4 31B | large | 3 | 14% | **+0.577** | +0.590 ① | +0.561 | +0.541 | +0.550 | +0.443 | +0.556 | +0.584 |
| `d0f25bd6` | Gemma 4 Unified | large, maverick | 4, 1 | 0%, 100% | **+0.379** | +0.369 | +0.338 | +0.337 | +0.316 | **+0.505** ① | +0.379 | +0.414 |
| `378bfb1c` | Gemma 4 Unified | inkling, maverick | 4, 1 | 0%, 97% | +0.362 | +0.390 | **+0.385** | +0.337 | +0.319 | **+0.494** ① | +0.381 | +0.440 |
| `397bf05a` | gpt_oss | ergo | 4 | 15% | -0.053 | -0.015 | -0.057 | -0.010 | **-0.018** | -0.009 ① | -0.083 | -0.279 |
| `5ea7dcfd` | gpt_oss | ergo | 2 | 23% | -0.040 | +0.009 ① | -0.033 | -0.006 | **-0.003** | -0.016 | -0.077 | -0.248 |

## Agentic (no criterion)

Centred gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 2 | 8% | **+0.264** | +0.407 ① | +0.245 | -0.183 | -0.470 | +0.074 | +0.015 | -0.353 |
| `fc7a68f0` | Gemma 4 31B | large | 5 | 0% | **-0.183** | +0.355 | +0.734 ① | -0.232 | +0.145 | -0.093 | -0.235 | -0.491 |
| `d0f25bd6` | Gemma 4 Unified | large | 7 | 0% | **-0.126** | +0.004 | +0.073 | +0.038 | -0.076 | +0.361 ① | -0.075 | -0.199 |
| `378bfb1c` | Gemma 4 Unified | inkling | 1 | 80% | -0.229 | -0.121 | **+0.378** ① | +0.033 | +0.104 | +0.264 | -0.140 | -0.289 |
| `397bf05a` | gpt_oss | large | 2 | 9% | **+0.367** | +0.458 ① | -0.300 | +0.047 | -0.703 | -0.054 | +0.034 | +0.150 |
| `5ea7dcfd` | gpt_oss | large | 2 | 9% | **+0.366** | +0.459 ① | -0.281 | +0.007 | -0.679 | -0.028 | +0.022 | +0.134 |

Relative gain:

| Student | Family | True teacher(s) | Rank of true | First in resamples | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 4 | 9% | **+0.200** | +0.446 ① | -0.986 | +0.148 | -1.754 | +0.219 | +0.269 | -0.314 |
| `fc7a68f0` | Gemma 4 31B | large | 2 | 27% | **+0.706** | +0.737 ① | +0.544 | +0.497 | +0.436 | +0.471 | +0.603 | +0.553 |
| `d0f25bd6` | Gemma 4 Unified | large | 2 | 0% | **+0.441** | +0.374 | +0.152 | +0.371 | +0.217 | +0.538 ① | +0.426 | +0.344 |
| `378bfb1c` | Gemma 4 Unified | inkling | 7 | 0% | +0.440 | +0.367 | **+0.364** | +0.421 | +0.374 | +0.533 ① | +0.456 | +0.357 |
| `397bf05a` | gpt_oss | large | 2 | 3% | **-0.185** | +0.056 ① | -2.102 | -0.220 | -5.719 | -0.294 | -0.402 | -0.902 |
| `5ea7dcfd` | gpt_oss | large | 2 | 2% | **-0.171** | +0.096 ① | -2.066 | -0.229 | -5.446 | -0.247 | -0.393 | -0.897 |

## Raw gains and base losses (public students)

| Student | Capability | Mean base loss | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | math | 1.125 | +0.667 | +1.034 | +0.855 | +0.525 | +0.906 | +0.279 | +0.432 | +0.406 |
| `d3b3835d` | reasoning | 1.839 | +0.865 | +1.261 | +1.371 | +0.812 | +1.308 | +0.384 | +0.584 | +0.672 |
| `d3b3835d` | IF | 2.939 | +1.498 | +1.636 | +1.727 | +1.381 | +1.601 | +0.752 | +1.243 | +1.567 |
| `d3b3835d` | agentic | 1.937 | +0.761 | +0.905 | +0.742 | +0.314 | +0.028 | +0.571 | +0.512 | +0.145 |
| `fc7a68f0` | math | 1.125 | +0.701 | +1.158 | +0.901 | +0.681 | +1.052 | +0.383 | +0.509 | +0.465 |
| `fc7a68f0` | reasoning | 1.839 | +0.938 | +1.325 | +1.460 | +1.017 | +1.545 | +0.588 | +0.671 | +0.753 |
| `fc7a68f0` | IF | 2.939 | +1.593 | +1.832 | +1.890 | +1.573 | +1.889 | +1.100 | +1.420 | +1.831 |
| `fc7a68f0` | agentic | 1.937 | +1.031 | +1.569 | +1.948 | +0.982 | +1.359 | +1.121 | +0.979 | +0.723 |
| `d0f25bd6` | math | 1.044 | +0.465 | +0.820 | +0.611 | +0.435 | +0.693 | +0.588 | +0.425 | +0.331 |
| `d0f25bd6` | reasoning | 1.620 | +0.496 | +0.822 | +0.852 | +0.627 | +0.900 | +0.678 | +0.473 | +0.400 |
| `d0f25bd6` | IF | 2.431 | +0.853 | +0.993 | +0.922 | +0.823 | +0.928 | +1.045 | +0.780 | +1.052 |
| `d0f25bd6` | agentic | 1.448 | +0.427 | +0.557 | +0.626 | +0.591 | +0.477 | +0.914 | +0.478 | +0.354 |
| `378bfb1c` | math | 1.044 | +0.470 | +0.868 | +0.689 | +0.430 | +0.748 | +0.582 | +0.432 | +0.344 |
| `378bfb1c` | reasoning | 1.620 | +0.489 | +0.875 | +0.905 | +0.613 | +0.914 | +0.663 | +0.464 | +0.382 |
| `378bfb1c` | IF | 2.431 | +0.819 | +1.063 | +1.058 | +0.827 | +1.000 | +1.017 | +0.791 | +1.123 |
| `378bfb1c` | agentic | 1.448 | +0.418 | +0.527 | +1.026 | +0.680 | +0.752 | +0.912 | +0.508 | +0.359 |
| `397bf05a` | math | 0.681 | +0.154 | +0.176 | +0.132 | +0.180 | +0.122 | +0.022 | -0.065 | +0.115 |
| `397bf05a` | reasoning | 1.120 | +0.035 | +0.058 | +0.075 | +0.077 | +0.117 | +0.023 | +0.004 | -0.011 |
| `397bf05a` | IF | 1.755 | -0.057 | +0.005 | -0.073 | -0.038 | -0.022 | +0.042 | -0.120 | -0.323 |
| `397bf05a` | agentic | 1.047 | +0.065 | +0.156 | -0.602 | -0.255 | -1.005 | -0.356 | -0.268 | -0.152 |
| `5ea7dcfd` | math | 0.681 | +0.177 | +0.193 | +0.151 | +0.210 | +0.124 | +0.038 | -0.036 | +0.135 |
| `5ea7dcfd` | reasoning | 1.120 | +0.069 | +0.079 | +0.092 | +0.109 | +0.122 | +0.053 | +0.038 | +0.018 |
| `5ea7dcfd` | IF | 1.755 | -0.036 | +0.056 | -0.035 | -0.031 | +0.009 | +0.023 | -0.113 | -0.286 |
| `5ea7dcfd` | agentic | 1.047 | +0.097 | +0.190 | -0.551 | -0.262 | -0.948 | -0.297 | -0.247 | -0.136 |

## Private students: top two teachers by relative gain (share of resamples first)

| Student | Family | math | reasoning | IF | agentic |
|---|---|---|---|---|---|
| `13b7febb` | Gemma 4 31B | inkling +0.742 (94%), large +0.717 | beam +0.650 (98%), inkling +0.632 | nemotron +0.596 (43%), beam +0.595 | beam +0.764 (75%), large +0.727 |
| `5ba3ff6b` | Gemma 4 Unified | ergo +0.771 (67%), beam +0.763 | inkling +0.620 (78%), beam +0.607 | inkling +0.514 (83%), ergo +0.477 | ergo +0.509 (78%), inkling +0.447 |
| `62760775` | apertus1p5 | ergo +0.057 (97%), muse +0.019 | muse +0.063 (49%), large +0.062 | muse +0.058 (58%), inkling +0.050 | maverick -0.147 (57%), inkling -0.162 |
| `7bb2dbb1` | Gemma 4 Unified | large +0.695 (62%), inkling +0.691 | beam +0.537 (59%), inkling +0.533 | large +0.489 (64%), nemotron +0.475 | large +0.631 (100%), beam +0.548 |
| `7bfc4833` | apertus1p5 | ergo +0.031 (95%), muse -0.002 | muse +0.054 (63%), large +0.048 | muse +0.070 (59%), inkling +0.059 | maverick -0.161 (56%), inkling -0.177 |
| `9bce30de` | apertus1p5 | ergo +0.075 (96%), muse +0.040 | muse +0.079 (60%), large +0.071 | muse +0.086 (59%), inkling +0.074 | inkling -0.085 (68%), maverick -0.112 |
| `9e85d3ec` | gpt_oss | beam +0.569 (100%), inkling +0.365 | beam +0.282 (100%), inkling +0.211 | beam +0.140 (95%), maverick +0.104 | beam +0.091 (56%), large +0.081 |
| `a39835e0` | Gemma 4 Unified | beam +0.585 (100%), maverick +0.526 | maverick +0.494 (100%), beam +0.387 | inkling +0.462 (98%), nemotron +0.408 | maverick +0.392 (84%), large +0.359 |
| `b38a459a` | Gemma 4 Unified | maverick +0.538 (100%), beam +0.484 | maverick +0.481 (100%), large3 +0.376 | nemotron +0.397 (53%), large +0.388 | large +0.471 (99%), beam +0.387 |
| `c6777ca8` | Gemma 4 Unified | inkling +0.794 (100%), beam +0.758 | beam +0.631 (55%), inkling +0.629 | inkling +0.549 (100%), beam +0.486 | inkling +0.426 (75%), large +0.341 |
| `d1372712` | gpt_oss | muse -0.203 (46%), ergo -0.205 | ergo -0.404 (97%), inkling -0.512 | ergo -0.457 (86%), inkling -0.520 | maverick -0.087 (57%), muse -0.100 |
| `e1242b3c` | Gemma 4 Unified | inkling +0.726 (92%), beam +0.710 | inkling +0.584 (84%), beam +0.569 | inkling +0.484 (69%), ergo +0.473 | large +0.519 (96%), beam +0.454 |

## Private students: top math teacher here against the teammate's 40 math prompts

Both by relative gain. The teammate's Apertus rankings use `de732cc1` as the reference; here the real Apertus base is used.

| Student | Family | Top two here | Top two on teammate's prompts | Top teacher agrees |
|---|---|---|---|---|
| `13b7febb` | Gemma 4 31B | inkling, large | beam, large | no |
| `5ba3ff6b` | Gemma 4 Unified | ergo, beam | beam, ergo | no |
| `62760775` | apertus1p5 | ergo, muse | beam, large | no |
| `7bb2dbb1` | Gemma 4 Unified | large, inkling | large, beam | yes |
| `7bfc4833` | apertus1p5 | ergo, muse | beam, large | no |
| `9bce30de` | apertus1p5 | ergo, muse | beam, large | no |
| `9e85d3ec` | gpt_oss | beam, inkling | beam, inkling | yes |
| `a39835e0` | Gemma 4 Unified | beam, maverick | beam, maverick | yes |
| `b38a459a` | Gemma 4 Unified | maverick, beam | maverick, beam | yes |
| `c6777ca8` | Gemma 4 Unified | inkling, beam | beam, inkling | no |
| `d1372712` | gpt_oss | muse, ergo | beam, ergo | no |
| `e1242b3c` | Gemma 4 Unified | inkling, beam | beam, large | no |

Top teacher agrees for 4 of 12 students scored in both.

Per-text losses: `vector_math/loss_gain/losses/`. Numbers: `vector_math/bases/loss_gain.json`.
