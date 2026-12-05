# Scoring metric

**Bottom line:** the scoring formula is not published. It runs on the server.
Neither the guide bundle nor `openapi.json` contains it. The quoted text and our
own dry-run receipts constrain it, though.

- The score is a proper-looking, roughly quadratic (Brier-like) penalty on
  probability cells.
- It is normalised so that an all-zero entry scores 50 on each split.
- The truth behind each cell is a token amount, and amounts also enter the score. Everything under "Inferred" is unverified.

## Quoted

Primary sources, fetched 2026-12-05.

Guide page `https://llmgenealogy.com/guide` is a JS app. Text below is from its
bundle `/assets/index-o2Br1J7c.js`.

- "Put a teacher ID directly under the student to use the same probability for
  all four capabilities. A capability-specific forecast overrides that default.
  Use a number from 0 to 1 for a teacher-wide guess. Token estimates go under a
  capability and use a mean in millions of tokens and optional variance in
  millions squared."
- "Use only the teacher IDs allowed for that student. **Omitted cells default to
  zero. An all-zero submission scores 50 on each challenge split.**"
- "Add `?dry_run=true` and include at least one public student. The preview
  scores the public students you included without using a submission slot.
  Compare previews using the same students. Official entries return both overall
  scores."
- "For an official entry, include every student ID from the challenge manifest,
  including the private set."
- "Each accepted entry starts a {cooldown_seconds/60}-minute cooldown. The
  cooldown drops to {reduced_cooldown_seconds/60} minutes at {reduced_cooldown_from}.
  Submit by {submission_deadline}." The organiser prompt adds "respect
  Retry-After on a 429".
- In the submission-detail heatmap code, the reference (truth) for a cell is a
  token amount `t`. A probability forecast is shown against `Number(t>0)`, with
  tooltips `P(distilled) = ${p}` and `Reference: ${t}M tokens`. The legend reads
  "Amount · 0 to 1B (log color)" and "Rounder corners indicate higher variance".
  So the truth matrix is students × capabilities × teachers of token counts
  (millions, up to ~1000M). For probability cells the target is "amount > 0".
- The landing-page animation lists example prompt sources (GSM8K, MMLU, IFEval,
  HumanEval, MBPP, TruthfulQA, ARC-Challenge, MMLU-Pro, SQuAD, BoolQ, QASC,
  DROP, MATH, MuSR, CommonsenseQA, AQuA-RAT). These are decorative and may hint
  at the distillation prompt pool.
- `openapi.json` (`/v1/submissions`): 200 = "Public dry-run scores", 429 = "Team
  cooldown", 403 = "Organizer key or submissions closed". It gives no scoring
  details.

### Schedule (manifest `https://llmgenealogy.com/v1/challenge`)

The manifest was fetched 2026-12-05. sha256 of the response body:
`658497b1514a28f4163341bbec96d4c2e8c4412f32a8e3c59ceaeb53d3ebe3e0`.

```json
{"id": "llm-genealogy-2026-12-05", "capabilities": ["reasoning","math","IF","agentic"],
 "cooldown_seconds": 1800, "submission_deadline": "2026-12-06T02:30:00+00:00",
 "reduced_cooldown_from": "2026-12-06T02:00:00+00:00", "reduced_cooldown_seconds": 300}
```

It lists 43 students (9 public, 34 private), each allowing all 8 teachers.

- Official entries are 30 minutes apart until 02:00 UTC, then 5 minutes apart
  until the deadline at 02:30 UTC. After 02:00 there is room for about 6
  official entries.
- Dry runs are unlimited and score public students only.
- Official entries need all 43 students. `{}` is valid for any student.

## Measured

From our dry runs in `src/experiments/manifest_baseline/results.json`.

Each run used one constant p for every cell of all 9 public students.

| p | aggregate | mean of per-student | null students (f1321c, 1332fa) | fc7a68 | d3b383 | d0f25b/378bfb | 5ea7dc/397bf0/fe289b |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.000 | 64.518 | 100.000 | 71.895 | 71.830 | 46.627 | 47.895 |
| 0.125 | 58.985 | 66.485 | 96.568 | 75.327 | 75.262 | 49.445 | 51.916 |
| 0.5 | 48.833 | 48.814 | 48.906 | 48.762 | 48.747 | 48.729 | 48.851 |

Any reading of the metric must reproduce these constraints:

1. **The aggregate is not the mean of per-student scores** (50.00 vs 64.52 at
   p=0). It is normalised per split so that all-zero scores exactly 50.
2. **Negative cells.** The null students have no teachers, and all-zero scores
   them 100. Their penalty is therefore the loss on negative cells alone:
   0, 3.432 and 51.094 at p = 0, 0.125 and 0.5. The ratio 51.094/3.432 = 14.9.
   Brier (p²) gives 16 and log loss gives about 5.2, so the rule is
   quadratic-like but not exactly p². A fit gives about 199·p² + 2.5·p.
3. **Near symmetry at p=0.5.** Every student scores about 48.8 at p=0.5,
   whatever its truth. That fits a symmetric rule on the indicator (Brier and
   log loss both behave this way). The small spread (48.73 to 48.91) means
   something else, probably amounts, enters too.
4. **Amounts matter.** fc7a68 and d3b383 differ by 0.065 at p=0 and at 0.125,
   but by only 0.015 at 0.5. Positive students also gain different amounts going
   from 0 to 0.125: +3.432, +2.818 and +4.021. Plain Brier on the indicator
   predicts about +10 for the d0f25b and gpt-oss groups. So positive cells are
   not scored as plain (1-p)². The reward for raising p on a positive cell looks
   amount-dependent.
5. **An exact identity.** fc7a68 and d3b383 gain exactly +3.432049 going from
   0 to 0.125. That is exactly what each null student loses.

## Inferred (unverified)

- A plausible form is a quadratic proper score on "teacher used" vs not, with
  extra weighting or terms from the token amount. It is normalised so all-zero
  = 50 per split, and perfect = 100. On aggregate numbers alone, a pure Brier
  model fits approximately: score ≈ 100·(1 − 2.05·Brier) with base rate
  π ≈ 0.24 positive cells. It predicts 48.8 at p=0.5 (observed 48.83) and 59.3
  at p=0.125 (observed 58.99).
- Candidate to test, not assert: aggregate = ½·(negative-cell score) +
  ½·(positive-cell score), pooled per split. All-zero gives 50 by construction.
- How `{mean, variance}` cells are scored is **unknown**; no source says. They
  could be Gaussian log-likelihood or CRPS against the amount, possibly in log
  space. It is also unknown whether an amount cell also gets the probability
  credit.

## Implications for choosing probabilities

- **Calibration matters, and hedging pays.** Under a quadratic proper rule, the
  best forecast is your true belief. Confident wrong answers cost a lot
  (p=0.5 everywhere is already below all-zero), while a small p on likely
  negatives costs little. Expected positive rate is about 0.2 to 0.25 of cells,
  roughly 1 to 2 teachers per capability.
- **Best constant control.** Pure Brier puts the best constant prior near
  π ≈ 0.2 to 0.24. Point 4 says positives are rewarded less than Brier
  predicts, so the optimum may sit lower (0.1 to 0.2). Dry-run sweeps of a
  constant p over {0.1, 0.15, 0.2, 0.25} on all 9 public students settle this
  cheaply.
- **Null students.** Some students have no teachers (2 of 9 public). An
  all-zero row scores them 100. Students with no distillation signal should
  get near-zero rows, not a prior. See `notes/students.md` for a layout tell,
  e.g. private Apertus `de732c`.
- **Token forecasts are a gamble until tested.** Do not use `{mean, variance}`
  in an official entry before a dry run shows it beats a probability on the
  same cells.
- **Safe dry-run test plan.** Use only the two null public students, whose
  truth is already known from the receipts:
  (a) single-cell p sweep {0.05, 0.1, 0.2, 0.3, 0.5, 1.0} to pin the
  negative-cell loss shape;
  (b) a few `{mean, variance}` values on one cell, e.g. mean 0 vs 10 vs 100,
  variance small vs large, to see how amount forecasts are penalised.
  Per-cell probing of *trained* public students would effectively read the
  answer key, so avoid it if the team wants a blind evaluation.

## Token-forecast probe (2026-12-05 21:45 UTC, dry runs, known-zero cells only)

Payload: the two no-teacher public students (1332faaf, f1321ca9), all 32 cells each,
same value in every cell; no other students sent.

| cell value | public score (both students identical) |
|---|---:|
| probability 0 | 100.000 |
| probability 0.02 | 99.968 |
| {"mean": 0, "variance": 0.01} | 80.000 |
| {"mean": 10, "variance": 1} | 20.000 |
| {"mean": 10, "variance": 100} | 43.371 |

A correct amount forecast of 0 still costs 20 points against probability 0, and a
wrong amount is penalised more when it's confident (variance 1 vs 100). So amount
cells are scored as a distribution, differently from probability cells. Positive cells
were not probed, because that would read the answer key. Conclusion: send
probabilities unless a method has a real token-amount estimate.

## Normalisation is pooled over the submitted set (2026-12-05 22:25 UTC)

The teammate's rule (`vector_math/results/scoring_rule.md` on the server) has the
right per-student loss, but its scale factor k is shared by every student in a
payload, not fitted per student:

    score = 100 − 50 · Σ_s L_s / Σ_s L_empty_s
    L_s = 50 · mean_t (max_c p_tc − Y_t)² + 30 · mean_c,t (p − y)² + amount term

The teammate saw a per-student k because they sent one student per dry run.

Checks, using K = 50 / mean empty loss ≈ 2.75 on the nine public students:

| Student | Prediction | Predicted | Observed |
|---|---|---:|---:|
| Copies | flat p | loss 80·p²·K ≈ 220·p² | 96.57 at 0.125, 86.27 at 0.25, 99.912 at 0.02 |
| Copies | one cell per teacher at 0.375, the rest at 0.16 (max form) | 76.2 | 76.2 |
| d3b3835d | uniform 0.29 | 69.2 | 69.3 |

The two-student probe at 0.02 scored 99.968 because that payload held only copies,
whose empty loss is 0, so K fell back to 1.

Consequences:
- The score is one pooled squared error, so every cell weighs the same in every student.
- The optimal cell value is the honest probability, with the teacher-level max term
  (weight 50/8 per teacher, against 30/32 per cell) pulling each teacher's largest
  cell toward P(teacher used in any capability).
