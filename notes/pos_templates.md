# Method B: part-of-speech templates

The code and the full mapping are in `src/experiments/tier01_pos_templates/`
(README, `run.py`). The final predictions are `predictions/pos_templates.json`.

## Method
- spaCy `en_core_web_sm` 3.8 tags the first 300 tokens of every response with
  UPOS. Newlines are kept as `NL`. The model is the teammate's copy, loaded
  read-only; spaCy and scikit-learn come from my own venv.
- Features are PoS 4- to 8-grams that occur in at least 3 responses (top 30k),
  weighted by sublinear tf-idf. One multinomial logistic regression (C=10) is
  trained per capability on the 8 teachers.
- The baseline is the same pipeline on lower-cased word 1- to 3-grams.
- gpt-oss responses keep only the final channel. Responses without one are
  dropped: 397bf05a keeps 113 of 200, 5ea7dcfd 66 of 200 and base 127 of 150.
  Students answer pilot prompts with tool calls far more often than the base,
  and that format shift would otherwise count as teacher evidence.
- **Scoring against the base.** For each prompt that both the student and its
  base answered, take the classifier's per-teacher probability shift (student
  minus base). Over prompts, compute the mean shift d and the paired z.
- **Gate.** g = clip((1 − sim)/0.2, 0, 1), where sim is the mean word-sequence
  similarity between the student's and the base's answers.
- **Mapping.** p = 0.02 + g·(p0 − 0.02). Here p0 = 0.22 + 0.38·min(1, rel·d/0.2)
  if z > 2, else p0 = 0.22. rel is the chance-corrected CV accuracy for that
  capability.
  - The mapping only raises probabilities. Shifts sum to zero across teachers,
    so a fall in one teacher's probability says little about absence.
  - p is capped at 0.6.
  - Capabilities with fewer than 10 paired prompts get the 0.22 prior. That
    covers gpt-oss agentic: base_gptoss agentic outputs had not arrived by
    21:28 UTC, and the students have only 4 to 15 final-channel agentic answers.
  - fe289b gets the 0.22 prior.

## Held-out accuracy on teacher text
Grouped 5-fold CV by prompt, 8 classes, chance is 0.125.

| capability | n | PoS templates | word n-grams |
|---|---:|---:|---:|
| reasoning | 360 | 0.731 | 0.828 |
| math | 387 | 0.783 | 0.806 |
| IF | 318 | 0.283 | 0.396 |
| agentic | 392 | 0.472 | 0.503 |

Word n-grams beat PoS templates here, unlike in the paper. Mistral Large 3 and
Maverick are near-perfectly separable on reasoning and math. Large 4 is
confused with Beam, and Beam with Inkling.

## Files for method F (team02)
In `/home/team02/ethan-weight-fingerprint/outputs/tier01/work/pos_templates/`:
- `raw_vectors.json`: label (students and bases) → capability → `{n, mean:
  {teacher: mean prob}}`.
- `confusion.json`: PoS model; capability → `{classes, counts}`, rows are the
  true teacher and columns the predicted teacher, from CV.
- `confusion_words.json`: the same for the word baseline.
- `diag.json`: per student and capability: shift, z, sim and gate.
- `cv_report.json`.
- The word-baseline counterparts have a `_words` suffix.

## Dry runs (3 used)
1. **51.08, first principled default.** The mapping was symmetric:
   sigmoid(logit 0.22 + 0.5·z), with a gate scale of 0.5. The null students
   scored 99.9, but every trained student except 378bfb1c fell below 50. z
   saturates for any fine-tuned student, and the zero-sum shifts pushed absent
   teachers to about 0.03.
2. **61.74, redesign (final).** One-sided, effect-size mapping scaled by
   reliability, the gpt-oss final-channel filter and a gate scale of 0.2.
   Per student: nulls 99.9, d3b383 74.5, fc7a68 67.6, 378bfb 59.1, d0f25b 58.1,
   397bf0 54.2, 5ea7dc 51.3, fe289b 56.0.
3. **61.79, word n-gram baseline**, same mapping.

For comparison, a constant 0.2 scores 61.08 (fc7a/d3b3 about 74, the gemma12
pair 51.8, gpt-oss 55.4). Most of the gain comes from the gate, which sends the
nulls to the floor. The teacher evidence helps the 12B pair (+6 to +7) and is
neutral to slightly harmful elsewhere: fc7a68 −6.5 and gpt-oss −1 to −4
against the constant.

## Per-student top teachers (p > prior)
| student | reasoning | math | IF | agentic |
|---|---|---|---|---|
| 1332faaf | floor (identical to base) | floor | floor | floor |
| f1321ca9 | floor (identical to base) | floor | floor | floor |
| 378bfb1c | maverick .60, beam .23 | maverick .60 | maverick .26 | maverick .25 |
| d0f25bd6 | maverick .60, beam .25, inkling .24 | maverick .60 | maverick .27 | maverick .27, large3 .24 |
| fc7a68f0 | beam .42, muse .33, inkling .28 | muse .42, ergo .27 | prior | large .26, inkling .25 |
| d3b3835d | muse .34, large .32, inkling .25 | large .35, muse .33 | beam .23 | inkling .30, ergo .25 |
| 397bf05a | beam .31, inkling .31, muse .29 | muse .40, maverick .30 | prior | prior |
| 5ea7dcfd | muse .29, inkling .26 | muse .50, inkling .26, maverick .25 | prior | prior |
| fe289b95 | prior | prior | prior | prior |

## Failures and caveats
- **Shared sibling direction.** Siblings move the same way. Both 12B students
  shift strongly to maverick, and the Gemma bases look like "nemotron" to the
  classifier, so every trained Gemma student shifts away from nemotron. Part
  of the signal is "left this base", not a specific teacher.
- **Conflict with method D.** Method D's identity probes say 378bfb1c is
  Inkling and d0f25bd6/d3b3835d are Mistral. This method puts maverick on top
  for both 12B students; inkling and Mistral get at most a small lift. For
  d3b3835d it agrees in part: Mistral Large 4 ranks 2nd on reasoning and 1st
  on math.
- IF attribution is weak (28% CV accuracy), so IF cells barely move.
- gpt-oss agentic is at the prior. Re-run `tag` and `apply` once base_gptoss
  agentic lands; it will still change little, because the students rarely
  emit a final channel there.
- Compute: CPU only. Tagging takes 8 s and CV 20 s on 224 cores. No API spend.
