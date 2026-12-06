# Isolation test: teacher classifiers on visible answers

**Result: the criterion is not met.** The true teacher has the highest mean probability in 3 of 10 cells with TF-IDF and 2 of 10 with embeddings; the bar fixed in advance was 6. Chance is about 1.25 of 10.

## Setup

- **Data:** the existing pilot generations in `data/pilot/` (read-only): 50 prompts each for math, reasoning and IF, answered by the eight teachers, four public students and two base models. The pilot has no student answers for agentic, so that capability is not tested.
- **Text used:** the visible answer only, as cleaned by the pilot (`cleaned.json`: final-answer channel, truncated to 250 words, empty answers dropped). No reasoning or thinking text.
- **Classifier:** one per capability and feature set; multinomial logistic regression with L2 penalty and class-balanced weights, trained on the teachers' answers only. No base model is used in training or scoring.
- **Features:** (a) TF-IDF over lower-cased word unigrams, vocabulary and weights fitted on the training answers; (b) OpenAI `text-embedding-3-large`, standardised on the training answers.
- **Cross-validation:** 5 folds grouped by prompt, so a held-out answer's prompt is never in training. The penalty strength was picked from four values by the same cross-validation, on teacher data only, so the quoted accuracy is slightly optimistic.
- **Spend:** 357,284 embedding tokens for 1,802 texts, about $0.05 at the $0.13 per million tokens I recall for this model (not checked against current pricing); far under the $5 cap. The embedding step ran inside the `angela` tmux session because the key is only set in that shell.
- CPU only. No Hugging Face requests, no submissions.

## 1. Cross-validated teacher accuracy

Chance is 12.5%.

| Capability | Teacher answers | TF-IDF accuracy | Embedding accuracy |
|---|---|---|---|
| math | 387 | 54% | 67% |
| reasoning | 360 | 52% | 66% |
| IF | 318 | 30% | 34% |

Per-teacher accuracy (share of that teacher's held-out answers labelled correctly):

| Capability | Features | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|---|
| math | TF-IDF word unigrams | 52% | 43% | 54% | 62% | 37% | 92% | 66% | 21% |
| math | OpenAI embeddings | 43% | 76% | 58% | 67% | 71% | 92% | 90% | 38% |
| reasoning | TF-IDF word unigrams | 47% | 30% | 35% | 60% | 32% | 90% | 74% | 39% |
| reasoning | OpenAI embeddings | 50% | 48% | 59% | 60% | 80% | 86% | 74% | 66% |
| IF | TF-IDF word unigrams | 0% | 26% | 28% | 29% | 16% | 56% | 50% | 0% |
| IF | OpenAI embeddings | 0% | 35% | 32% | 27% | 11% | 60% | 56% | 15% |

Usable teacher answers per capability (the rest were empty):

| Capability | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|
| math | 46 | 49 | 48 | 48 | 49 | 50 | 50 | 47 |
| reasoning | 36 | 46 | 46 | 47 | 41 | 50 | 50 | 44 |
| IF | 26 | 46 | 47 | 41 | 38 | 50 | 50 | 20 |

- The teachers are distinguishable on math and reasoning (about half to two thirds correct) and barely on IF (about 30%).
- So on IF, the test below has little power whatever the students did.

## 2 and 3. Students: mean predicted probability per teacher, and the criterion

### TF-IDF word unigrams: 3 of 10 cells, criterion not met

| Student | Capability | Answers | True teacher | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | Top | Rank of true | Hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | math | 50 | large | **0.36** | 0.01 | 0.08 | 0.24 | 0.01 | 0.06 | 0.07 | 0.17 | large | 1 | yes |
| `d3b3835d` | reasoning | 50 | large | **0.24** | 0.07 | 0.08 | 0.18 | 0.05 | 0.12 | 0.10 | 0.17 | large | 1 | yes |
| `d3b3835d` | IF | 50 | large | **0.11** | 0.18 | 0.13 | 0.12 | 0.11 | 0.13 | 0.15 | 0.08 | beam | 6 | no |
| `fc7a68f0` | math | 50 | large | **0.17** | 0.01 | 0.09 | 0.35 | 0.02 | 0.12 | 0.04 | 0.21 | muse | 3 | no |
| `fc7a68f0` | reasoning | 50 | large | **0.17** | 0.08 | 0.14 | 0.17 | 0.05 | 0.11 | 0.16 | 0.12 | large | 1 | yes |
| `fc7a68f0` | IF | 50 | large | **0.10** | 0.15 | 0.12 | 0.14 | 0.09 | 0.16 | 0.16 | 0.08 | maverick | 6 | no |
| `397bf05a` | math | 47 | beam | 0.11 | **0.17** | 0.09 | 0.13 | 0.18 | 0.10 | 0.09 | 0.14 | ergo | 2 | no |
| `397bf05a` | reasoning | 37 | none (not scored) | 0.07 | 0.24 | 0.12 | 0.10 | 0.22 | 0.09 | 0.07 | 0.10 | beam | – | – |
| `397bf05a` | IF | 14 | ergo | 0.08 | 0.13 | 0.12 | 0.15 | **0.12** | 0.19 | 0.14 | 0.06 | maverick | 6 | no |
| `5ea7dcfd` | math | 34 | beam | 0.13 | **0.10** | 0.15 | 0.18 | 0.15 | 0.04 | 0.08 | 0.16 | muse | 6 | no |
| `5ea7dcfd` | reasoning | 26 | none (not scored) | 0.07 | 0.24 | 0.08 | 0.12 | 0.15 | 0.10 | 0.13 | 0.10 | beam | – | – |
| `5ea7dcfd` | IF | 2 | ergo | 0.06 | 0.19 | 0.18 | 0.14 | **0.08** | 0.18 | 0.13 | 0.03 | beam | 6 | no |

### OpenAI embeddings: 2 of 10 cells, criterion not met

| Student | Capability | Answers | True teacher | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | Top | Rank of true | Hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | math | 50 | large | **0.29** | 0.01 | 0.05 | 0.29 | 0.02 | 0.13 | 0.03 | 0.19 | muse | 2 | no |
| `d3b3835d` | reasoning | 50 | large | **0.30** | 0.05 | 0.04 | 0.17 | 0.03 | 0.09 | 0.10 | 0.20 | large | 1 | yes |
| `d3b3835d` | IF | 50 | large | **0.13** | 0.17 | 0.12 | 0.17 | 0.12 | 0.14 | 0.08 | 0.05 | beam | 4 | no |
| `fc7a68f0` | math | 50 | large | **0.20** | 0.01 | 0.06 | 0.36 | 0.02 | 0.09 | 0.04 | 0.21 | muse | 3 | no |
| `fc7a68f0` | reasoning | 50 | large | **0.22** | 0.10 | 0.07 | 0.15 | 0.02 | 0.17 | 0.14 | 0.13 | large | 1 | yes |
| `fc7a68f0` | IF | 50 | large | **0.12** | 0.20 | 0.10 | 0.16 | 0.08 | 0.17 | 0.11 | 0.06 | beam | 4 | no |
| `397bf05a` | math | 47 | beam | 0.15 | **0.16** | 0.09 | 0.22 | 0.14 | 0.08 | 0.04 | 0.13 | muse | 2 | no |
| `397bf05a` | reasoning | 37 | none (not scored) | 0.06 | 0.38 | 0.12 | 0.07 | 0.14 | 0.08 | 0.07 | 0.08 | beam | – | – |
| `397bf05a` | IF | 14 | ergo | 0.09 | 0.20 | 0.10 | 0.11 | **0.08** | 0.26 | 0.12 | 0.05 | maverick | 7 | no |
| `5ea7dcfd` | math | 34 | beam | 0.21 | **0.08** | 0.09 | 0.25 | 0.09 | 0.08 | 0.06 | 0.13 | muse | 7 | no |
| `5ea7dcfd` | reasoning | 26 | none (not scored) | 0.08 | 0.25 | 0.09 | 0.11 | 0.16 | 0.11 | 0.10 | 0.12 | beam | – | – |
| `5ea7dcfd` | IF | 2 | ergo | 0.06 | 0.18 | 0.12 | 0.07 | **0.08** | 0.43 | 0.04 | 0.03 | maverick | 4 | no |

- Bold marks the true teacher's probability. The ten scored cells are those with a true teacher; the two gpt_oss reasoning rows have none and are shown for completeness.
- Hits: `d3b3835d` math (TF-IDF only), `d3b3835d` reasoning (both), `fc7a68f0` reasoning (both). No IF cell and no gpt_oss cell is a hit under either feature set.
- Even the hits are narrow: the winning probability is 0.17 to 0.36, with `muse` and `nemotron` close behind.
- `5ea7dcfd` IF rests on 2 usable answers and `397bf05a` IF on 14, because those students mostly returned no final answer.

## 4. Diagnostic only: what the base models' answers are classified as

Not part of the method. It shows what the classifiers say about a model that was taught by none of the teachers.

| Base | Capability | Features | Answers | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | Top |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_gemma | math | TF-IDF word unigrams | 50 | 0.19 | 0.02 | 0.01 | 0.11 | 0.02 | 0.15 | 0.16 | 0.35 | nemotron |
| base_gemma | math | OpenAI embeddings | 50 | 0.18 | 0.01 | 0.03 | 0.25 | 0.02 | 0.26 | 0.05 | 0.19 | maverick |
| base_gemma | reasoning | TF-IDF word unigrams | 50 | 0.09 | 0.03 | 0.03 | 0.15 | 0.04 | 0.30 | 0.12 | 0.24 | maverick |
| base_gemma | reasoning | OpenAI embeddings | 50 | 0.18 | 0.04 | 0.03 | 0.15 | 0.04 | 0.15 | 0.12 | 0.29 | nemotron |
| base_gemma | IF | TF-IDF word unigrams | 50 | 0.11 | 0.12 | 0.14 | 0.12 | 0.10 | 0.16 | 0.19 | 0.07 | large3 |
| base_gemma | IF | OpenAI embeddings | 50 | 0.12 | 0.18 | 0.13 | 0.17 | 0.08 | 0.15 | 0.11 | 0.07 | beam |
| base_gptoss | math | TF-IDF word unigrams | 48 | 0.25 | 0.05 | 0.12 | 0.07 | 0.05 | 0.02 | 0.26 | 0.18 | large3 |
| base_gptoss | math | OpenAI embeddings | 48 | 0.16 | 0.05 | 0.12 | 0.05 | 0.11 | 0.04 | 0.16 | 0.31 | nemotron |
| base_gptoss | reasoning | TF-IDF word unigrams | 41 | 0.07 | 0.27 | 0.03 | 0.11 | 0.02 | 0.14 | 0.17 | 0.18 | beam |
| base_gptoss | reasoning | OpenAI embeddings | 41 | 0.32 | 0.05 | 0.02 | 0.09 | 0.06 | 0.03 | 0.07 | 0.36 | nemotron |
| base_gptoss | IF | TF-IDF word unigrams | 38 | 0.10 | 0.12 | 0.13 | 0.09 | 0.10 | 0.16 | 0.19 | 0.10 | large3 |
| base_gptoss | IF | OpenAI embeddings | 38 | 0.10 | 0.12 | 0.11 | 0.08 | 0.15 | 0.12 | 0.18 | 0.14 | large3 |

True teacher's probability, student against its untrained base (diagnostic only):

| Student | Capability | True teacher | Features | Base | Student | Change |
|---|---|---|---|---|---|---|
| `d3b3835d` | math | large | TF-IDF word unigrams | 0.19 | 0.36 | +0.16 |
| `d3b3835d` | math | large | OpenAI embeddings | 0.18 | 0.29 | +0.10 |
| `d3b3835d` | reasoning | large | TF-IDF word unigrams | 0.09 | 0.24 | +0.15 |
| `d3b3835d` | reasoning | large | OpenAI embeddings | 0.18 | 0.30 | +0.13 |
| `d3b3835d` | IF | large | TF-IDF word unigrams | 0.11 | 0.11 | -0.00 |
| `d3b3835d` | IF | large | OpenAI embeddings | 0.12 | 0.13 | +0.01 |
| `fc7a68f0` | math | large | TF-IDF word unigrams | 0.19 | 0.17 | -0.02 |
| `fc7a68f0` | math | large | OpenAI embeddings | 0.18 | 0.20 | +0.02 |
| `fc7a68f0` | reasoning | large | TF-IDF word unigrams | 0.09 | 0.17 | +0.08 |
| `fc7a68f0` | reasoning | large | OpenAI embeddings | 0.18 | 0.22 | +0.04 |
| `fc7a68f0` | IF | large | TF-IDF word unigrams | 0.11 | 0.10 | -0.01 |
| `fc7a68f0` | IF | large | OpenAI embeddings | 0.12 | 0.12 | -0.01 |
| `397bf05a` | math | beam | TF-IDF word unigrams | 0.05 | 0.17 | +0.11 |
| `397bf05a` | math | beam | OpenAI embeddings | 0.05 | 0.16 | +0.11 |
| `397bf05a` | IF | ergo | TF-IDF word unigrams | 0.10 | 0.12 | +0.02 |
| `397bf05a` | IF | ergo | OpenAI embeddings | 0.15 | 0.08 | -0.07 |
| `5ea7dcfd` | math | beam | TF-IDF word unigrams | 0.05 | 0.10 | +0.04 |
| `5ea7dcfd` | math | beam | OpenAI embeddings | 0.05 | 0.08 | +0.03 |
| `5ea7dcfd` | IF | ergo | TF-IDF word unigrams | 0.10 | 0.08 | -0.02 |
| `5ea7dcfd` | IF | ergo | OpenAI embeddings | 0.15 | 0.08 | -0.07 |

- The bases are not classified uniformly: on math and reasoning the classifiers put up to 0.36 on one teacher for a model no teacher trained. That built-in lean is as large as the students' winning probabilities, which is one reason the raw ranking fails.
- The true teacher's probability is higher for the student than for its base in 6 of 10 cells with TF-IDF and 7 of 10 with embeddings. The rise is clear (+0.10 to +0.16) for `d3b3835d` on math and reasoning and for `397bf05a` on math; elsewhere it is small or negative, and on IF it is never above +0.02.
- This comparison uses a base model, so it cannot be part of an isolation method. It only indicates where a teacher signal exists in the answers at all.

## Limits

- 50 prompts per capability, one decoding per model, answers cut at 250 words.
- Teachers were sampled through an API with reasoning on; students ran locally with a token limit. Differences in answer length and format between those settings are visible to the classifier and unrelated to distillation.
- The criterion and features were fixed before the student results were read; nothing was tuned on students.

Raw numbers: `vector_math/bases/iso_test.json`. Scripts: `vector_math/bases/iso_embed.py`, `iso_test.py`, `write_iso_md.py`.
