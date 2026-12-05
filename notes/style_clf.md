# Method A: output-style classifier (style_clf)

Code is in `src/experiments/tier01_style_clf/` and predictions in
`predictions/style_clf.json`.

## Method
- Classifier per capability over the 8 teachers. TF-IDF (word 1-2 and char_wb 2-5,
  sublinear) with multinomial LR (C=10, class-balanced). Trained on the teacher final
  answers, cut to 1500 characters to match Gemma's 400-token budget.
- GroupKFold(5) by prompt. Every fold also scores the student and base answers to its
  held-out prompts, so all student probabilities are out-of-fold.
- gpt-oss text is parsed from `raw`: the final channel, else the analysis channel.
- Reasoning variant (gpt-oss only): a classifier trained on teacher reasoning traces
  scores the students' and base's analysis channels. maverick and large3 return no
  reasoning, so their cells keep the answer evidence.
- Base normalisation: per student and capability, a paired difference (student prob
  minus base prob on the same prompt) over common prompts gives a z per teacher.

## Mapping (`predict.py`; fixed before the first dry run except the gpt-oss reasoning swap)
- A student byte-identical to its base on at least 95% of prompts gets 0.02 in every
  cell. This applies to 1332faaf and f1321ca9, which match on 100%.
- Every other student: logit p = logit(0.28) + k·z'. Here z' = clip(z, -3, 4), halved
  when negative. k = 0.6·(acc − 1/8)/(7/8), where acc is the grouped-CV accuracy of the
  capability. p is then clipped to [0.05, 0.85].
- A capability with no paired base evidence gets half the student's mean shift over its
  other capabilities. This covers gpt-oss agentic, because base_gptoss agentic was
  still not generated.
- fe289b95 (weights only) gets 0.22 in every cell.

## Held-out accuracy on teacher text
Grouped-by-prompt CV, 8-way (chance 0.125).

| features | reasoning | math | IF | agentic |
|---|---:|---:|---:|---:|
| TF-IDF answer | 0.742 | 0.762 | 0.358 | 0.490 |
| bge-base embedding + LR, answer | 0.458 | 0.607 | 0.239 | 0.365 |
| TF-IDF reasoning trace (6 teachers) | 0.896 | 0.895 | 0.894 | 0.928 |

Embeddings were clearly worse than TF-IDF and are not used. Teacher records per
capability: large is thin (36/46/26/48) and nemotron IF has only 20.

## Dry runs (9 public students)
| run | public score | notes |
|---|---:|---|
| 1. TF-IDF answer, principled default | 55.28 | gpt-oss 49.3 / 45.9, fc7a68f0 48.5 |
| 2. + gpt-oss reasoning-channel evidence | 60.96 | gpt-oss 55.9 / 59.2; d3b3835d 58.1 (base_gemma agentic arrived, agentic changed) |

The best constant (0.22) scores 61.1, so this method alone does not beat the prior.
Per student in run 2: 1332faaf 99.9, f1321ca9 99.9, 378bfb1c 60.5, d0f25bd6 57.1,
d3b3835d 58.1, fc7a68f0 47.9, 397bf05a 55.9, 5ea7dcfd 59.2, fe289b95 56.0. Two dry runs
were left unused.

## Top teachers per student (run 2 predictions)
- 1332faaf, f1321ca9: identical to base, so 0.02 everywhere.
- 378bfb1c: maverick in every capability (0.68 reasoning/math, 0.42 IF, 0.51 agentic).
- d0f25bd6: maverick in reasoning, math and IF; agentic large 0.45.
- fc7a68f0: reasoning beam/inkling 0.68; math muse 0.69; IF flat; agentic ergo 0.51.
- d3b3835d: reasoning large 0.68; math muse 0.69 and large 0.64; IF flat; agentic ergo 0.51.
- 397bf05a, 5ea7dcfd: large (Mistral Large 4) 0.76 in reasoning, math and IF, from the
  reasoning channel, where the paired z is +9 to +26. The student analysis channel reads
  "The user is asking me to…".

## Conflict with method D (identity probes)
Method D finds 378bfb1c self-identifying as Inkling and d0f25bd6/d3b3835d as Mistral.
This classifier puts maverick on 378bfb1c and d0f25bd6. Their answers adopt a
Llama-like "To find X, we need to follow these steps" template, which may be generic SFT
style rather than Maverick specifically. d3b3835d's `large` signal agrees with method D.

## Artifacts for method F
- `/home/team02/ethan-weight-fingerprint/outputs/tier01/work/style_clf/tfidf_answer.json`:
  - `confusion[cap]`: 8x8 counts, rows = true teacher, cols = predicted, order in `teachers`
  - `acc[cap]`
  - `means[cap][label]`: raw mean teacher-probability vectors for every student and base
  - `paired[student][cap]`: n, mean_diff, z
  - `identical_to_base`
- `/home/team02/ethan-weight-fingerprint/outputs/tier01/work/style_clf/tfidf_reasoning.json`:
  the same for the reasoning-trace classifier (gpt-oss labels only; maverick and large3
  rows are empty).
- `/home/team02/ethan-weight-fingerprint/outputs/tier01/work/style_clf/bge_answer.json`:
  the embedding variant (not used).

## Failures and cost
- base_gptoss agentic was still missing at the final run, so gpt-oss agentic cells use
  the fallback. Re-running assemble.sh, then run.py and predict.py, picks it up.
- The first embedding run hit a read-only `HF_HUB_CACHE=/var/cache/...` set in the server
  environment. The fix was to unset it and use `HF_HOME=/home/team02/hf-cache`, where
  bge-base (about 0.4 GB) was downloaded.
- Compute: CPU only. TF-IDF CV takes about 30 s and the embedding pass a few minutes. No API spend
  beyond the 2 dry runs.
