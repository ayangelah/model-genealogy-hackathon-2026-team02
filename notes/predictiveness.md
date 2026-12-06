# Blind predictiveness tests for G, H and ens_IF_GH (2026-12-06)

Question: do G (`logit_kl_family`), H (`llm_dna`) and `ens_IF_GH` carry
student-specific information about which teacher was distilled, or do they score
through shape (IF higher than other capabilities, one or two spikes per row) and
global teacher base rates? Answered blind: the public answer key was not read, no
single cell of a trained student was varied, and no labels were inferred from
receipts. Code: `src/experiments/tier2_autoresearch/blind.py`.

## Pre-registration (written before any dry run of these tests)

Public students: 2 null (1332faaf, f1321ca9, 0.02 everywhere), 7 trained. One
trained student, fe289b95 (weights-only, about 70B), is flat 0.22 in every method,
so permuting it is a no-op: **6 informative students**. They form three base-model
pairs with near-identical method rows: Gemma-4 31B (fc7a68f0, d3b3835d), Gemma-4 12B
(378bfb1c, d0f25bd6) and gpt-oss-20b (397bf05a, 5ea7dcfd). The effective sample is
closer to 3 than 6.

Methods: `ens_IF_GH` (IF = mean(G, H), 0.22 elsewhere), `logit_kl_family_only_IF`
(G on IF), `llm_dna_only_IF` (H on IF). Real scores come from existing receipts
(66.2997, 65.8049, 66.2389) after checking each receipt payload equals the current
file. The two `ens_IF_GH` receipts (22:29:08, 22:29:26) agree to 4 decimals, so the
server is deterministic.

**Test 1, permutation null: 60 dry runs.** 20 permutations per method, seeds 0–19.
Seed k: `random.Random(k)`, then for each of the 7 trained students in sorted-id
order one `rng.sample(teachers, 8)`. That permutation is applied to all four
capabilities of the student. Null rows are untouched. The same 20 permutation sets
are used for all three methods, so the comparisons are paired. Statistics:
- the aggregate `public_score`, and separately each student's score from
  `public_student_scores`. The aggregate is pooled, not the mean of per-student
  scores, and is never rebuilt from them;
- rank of the real score among the 21 values (1 = best);
- p = (1 + #{perm ≥ real − 1e-9}) / 21. The floor is 0.048.

Caveat fixed in advance: a single-spike row (the Gemma-12B pair) keeps its spike on
the same teacher in 1 of 8 permutations, so a per-student p near 0.1–0.15 is
expected even if the method is right. The aggregate is the main test. Noise check:
the null students and fe289b95 must score identically in every run.

**Test 2, teacher-average prior: 3 dry runs.** For each method, each of the 7
trained rows is replaced by the mean over the 7 trained public students, per
(capability, teacher). The prior is in-sample, since each student's own row is in its
mean, and fe289b95's flat row dilutes it. Decomposition against gated 0.22 (62.39):
shape = permutation mean − 62.39, base rate = prior − 62.39, which-teacher = real −
permutation mean.

**Added control, pair swap: 3 dry runs.** Swap whole rows between pair partners
(fc7a68f0↔d3b3835d, 378bfb1c↔d0f25bd6, 397bf05a↔5ea7dcfd), once per method. An
unchanged score means the signal is at base-model level, or the partners share
teachers. These runs can't tell the two apart, and no attempt is made to.

**Test 3, agreement: no dry runs.** Spearman correlation with average ranks for
ties, NaN for a constant vector:
- G vs H per public student, on 32 cells and on the 8 IF cells;
- G vs H on IF for the 15 private students both cover. G's private rows vary only
  on IF;
- Tier 1 ensemble vs G and vs H on public students;
- a mismatched null, G of student i vs H of student j, for same-base and
  different-base pairs;
- per-student agreement against per-student gain of `ens_IF_GH` over `gate022`, from
  the existing receipts.

Budget: 66 dry runs, under the cap of 75. Only summaries are committed (real, mean,
SD, rank, p). Per-permutation scores stay in `outputs/`, and no permutation is
singled out.

## Results (2026-12-06 00:30 UTC, 66 dry runs, all pre-registered)

One roster GET timed out before its POST and was resumed, so 66 POSTs went out in
total. The null students and fe289b95 scored the same in every permutation run. Summaries are
in `src/experiments/tier2_autoresearch/blind_summary.json` and
`blind_agreement.json`. Per-permutation receipts stay in `outputs/` and were not
inspected one by one.

### Test 1: permutation null (20 per method)

| Method | Real | Perm mean ± SD | Real − mean | Rank /21 | p |
|---|---:|---:|---:|---:|---:|
| `ens_IF_GH` | 66.30 | 62.40 ± 0.86 | +3.90 (4.5 SD) | 1 | 0.048 (floor) |
| G on IF | 65.80 | 62.39 ± 1.19 | +3.42 (2.9 SD) | 1 | 0.048 (floor) |
| H on IF | 66.24 | 61.83 ± 1.01 | +4.41 (4.3 SD) | 1 | 0.048 (floor) |

Per student: real − perm mean, with the p-value in brackets. Rank and p can disagree for one
student, e.g. H on fc7a68f0 is rank 17 with p = 1.00, because some permutations tie the real
score and the pre-registered rule counts ties (≥) against the method.

| Pair (base) | Student | `ens_IF_GH` | G on IF | H on IF |
|---|---|---:|---:|---:|
| Gemma-4 31B | fc7a68f0 | +0.6 (0.43) | +2.2 (0.24) | −0.7 (1.00) |
| | d3b3835d | +1.1 (0.19) | +2.8 (0.19) | −0.6 (0.71) |
| Gemma-4 12B | 378bfb1c | +4.3 (0.33) | +5.6 (0.43) | +2.5 (0.43) |
| | d0f25bd6 | +6.4 (0.14) | +6.4 (0.29) | +5.8 (0.14) |
| gpt-oss-20b | 397bf05a | +7.9 (0.048) | +6.3 (0.095) | +9.6 (0.048) |
| | 5ea7dcfd | +11.2 (0.048) | +8.0 (0.095) | +14.0 (0.048) |

The permutation mean sits on gated 0.22 (62.39), so the shape of these rows earns
nothing by itself: spikes on the wrong teachers cost as much as the IF lift gains.
The constant IF 0.30 shape (64.55) is a different and stronger shape that these
methods don't use.

### Test 2: teacher-average prior (in-sample mean of the 7 trained rows)

| Method | Real | Prior | Perm mean | Base rate (prior − gate) | Which teacher (real − perm mean) | Real − prior |
|---|---:|---:|---:|---:|---:|---:|
| `ens_IF_GH` | 66.30 | 63.86 | 62.40 | +1.46 | +3.90 | +2.44 |
| G on IF | 65.80 | 63.44 | 62.39 | +1.05 | +3.42 | +2.36 |
| H on IF | 66.24 | 64.09 | 61.83 | +1.70 | +4.41 | +2.15 |

The prior beats the permutation mean, so the methods' average teacher profile
carries some global information. Real still beats the prior by about 2.2–2.4. The
prior loses most on the gpt-oss pair (−5.7 and −8.5 for `ens_IF_GH`) and the
Gemma-12B pair (about −4 each), and is about level on the Gemma-31B pair. The prior
is in-sample, so this gap understates the true one. The prior also moves fe289b95 off its
flat 0.22 row, so real − prior isn't only about the six covered students.

### Added control: pair swap

| Method | Real | Rows swapped within pairs |
|---|---:|---:|
| `ens_IF_GH` | 66.30 | 66.25 |
| G on IF | 65.80 | 65.80 |
| H on IF | 66.24 | 66.15 |

Swapping whole rows between same-base partners changes nothing. Whatever the methods
know is at the level of the base-model pair, or the partners share teachers. These
runs can't separate the two, and no attempt was made.

### Test 3: agreement (Spearman, no dry runs)

Not pre-registered: the top-1 and top-2 overlap, the private same-base mismatched null and its shuffle p. They were added after the first Spearman output showed ties at 0.22 swamping the 8-cell ranks.

| Student | G–H, 32 cells | G–H, IF | G–H IF top-1 / top-2 overlap | T–G, IF | T–H, IF | `ens_IF_GH` gain over gate |
|---|---:|---:|---|---:|---:|---:|
| fc7a68f0 | 0.26 | −0.41 | 0 / 0 | −0.21 | 0.05 | −0.65 |
| d3b3835d | 0.00 | −0.61 | 0 / 0 | 0.37 | 0.02 | +0.48 |
| 378bfb1c | 0.31 | −0.01 | 1 / 1 | −0.17 | 0.71 | +6.07 |
| d0f25bd6 | 0.28 | 0.23 | 1 / 1 | 0.14 | 0.24 | +7.18 |
| 397bf05a | 0.39 | 0.39 | 0 / 1 | 0.24 | 0.57 | +8.14 |
| 5ea7dcfd | 0.33 | 0.50 | 0 / 1 | 0.61 | 0.83 | +10.92 |

- Agreement and gain line up across the six. Spearman of G–H IF agreement against
  gain is 0.94, and 0.83 on 32 cells. With three pairs this is closer to 3 points
  than 6.
- On the Gemma-31B pair, G and H disagree outright (G picks large3 or large, H picks
  maverick or ergo), and the ensemble gains nothing. On the Gemma-12B pair both pick maverick. On
  gpt-oss, G picks beam and H picks large, and both have ergo second.
- The 8-cell Spearman is dominated by near-0.22 noise; G has many exact 0.22s. So
  the top-1 and top-2 overlap is the more relevant column.
- Mismatched null on public: G of i against H of j averages −0.04 for same-base
  pairs and 0.01 for different-base pairs. The matched mean is 0.01, so on public,
  rank agreement is no higher than for mismatched students.
- **Private, 15 students both cover.** Matched IF Spearman averages 0.04: top-1
  matches 3 of 15 (all maverick), and top-2 overlap averages 0.73. Chance is 1/8 and
  0.5. On the 13 Gemma-12B private students, matched against mismatched within the
  same base gives Spearman 0.12 vs −0.05, top-1 0.23 vs 0.10, and top-2 0.77 vs
  0.44. Shuffling which H row pairs with which G row (2,000 shuffles, seed 0) gives
  p = 0.028 for top-2 overlap and p = 0.063 for Spearman. Within one base family,
  the two methods agree a little beyond the family template, which is weak evidence
  of student-level signal on private 12B students.

## Verdict

- **Yes, something is predictive, and it is "which teacher", not shape.** All three
  methods beat all 20 of their own label permutations (p = 0.048, the floor). They
  sit 3.4–4.4 points, or 3–4.5 permutation SDs, above them, and the permuted shape
  alone scores the same as gated 0.22. The methods also beat their own global
  teacher profile by about 2.4.
- **It lives in two of three base families, and only in IF-cell evidence.** It is clear on the
  gpt-oss pair (397bf05a, 5ea7dcfd), present on the Gemma-12B pair (378bfb1c,
  d0f25bd6: +4 to +6 over the permutation mean, though one spike moves only 1 time in
  8, so per-student p is weak by construction). On the Gemma-31B pair it is weak for
  G (rank 1 on both students, +2.2 and +2.8, p 0.19–0.24) and absent for H and the
  ensemble. Only
  IF was permutation-tested, since all three files put 0.22 elsewhere. The existing
  single-capability receipts for reasoning, math and agentic have not been split into shape
  and which-teacher.
- **Which teacher, not which capability.** Each permutation moves a teacher's label in
  all four capabilities at once, so these tests show the methods know which teachers a
  student used. They do not show distillation on IF. The score's teacher term takes each
  teacher's largest cell, so an IF spike earns it whatever capability the teacher was
  used for. In the structure shape (calibrated GH IF evidence at q 0.35, r 0.08), moving
  the evidence into reasoning, math or agentic keeps 93 to 99% of its gain over the
  matched constant (`notes/brier_structure.md`, teacher-level vs cell-level gain). The
  IF-specific part is about 0.06 to 0.35 points, almost all on the Gemma-12B pair.
  `ens_IF_GH` was not re-placed.
- **Student-specific or base-specific: unresolved on public.** The pair swap leaves
  the score unchanged, so public data can't tell "knows this student" from "knows
  this base family" (or partners sharing teachers). The private Gemma-12B agreement
  (top-2 p = 0.028) hints at some within-family, student-level signal. It has no
  ground truth.
- **Confidence.** The effective sample is 3 base-model pairs, not 7 students, and
  fe289b95 is uncovered. With 20 permutations the smallest possible p is 0.048. The
  p-values don't correct for `ens_IF_GH` being chosen from about 40 dry runs. G and H
  on IF were chosen less, and each passes alone. Treat it as real signal on about two
  base families' IF, with an expected private gain well under the public +3.9, and
  near zero for bases like Gemma-31B where G and H disagree.

## Follow-up: do reasoning, math and agentic carry which-teacher signal? (pre-registered 00:45 UTC)

Approved by the user through the orchestrator; it uses the 9 spare dry runs (75 in
total). The blind rules are the same: whole payloads, all 9 public students.

- **Base.** `predictions/struct_GH_IF_IF_k1.5.json`, 69.6685 on public (receipt from
  00:25:53, not re-run). IF holds the calibrated GH evidence, and the other three
  capabilities are 0.08.
- **Variant per capability C** (reasoning, math, agentic): IF stays as in the base.
  For each of the 6 covered trained students:
  - x_t = mean(G[C][t], H[C][t]);
  - C's cells become 0.08 + 1.5·(x_t − mean_t x), clipped to [0.02, 0.9];
  - the two null students and fe289b95 stay as in the base.

  The files are `predictions/autoC_{reasoning,math,agentic}.json`. H is flat (0.22)
  in agentic for the gpt-oss pair, so there agentic evidence is G at half strength.
- **Shuffles.** Seeds 0 and 1. `random.Random(seed)`, then one
  `rng.sample(teachers, 8)` per trained student in sorted-id order (the same scheme as
  Test 1), applied only to C's cells. The payloads go under
  `outputs/tier2_autoresearch/blind/payloads/`.
- **Runs.** 3 capabilities × (real + 2 shuffles) = 9 dry runs.
- **Decision rule.** C adds signal only if its real run beats both 69.6685 and both of
  its shuffles. With 2 shuffles, chance alone passes the shuffle part 1 time in 3. A
  pass is a screen, not a test.

### Results (00:47 UTC, 9 dry runs; 75 of 75 used)

| C | Real | Base | Shuffle 0 | Shuffle 1 | Passes? |
|---|---:|---:|---:|---:|---|
| reasoning | 69.44 | 69.67 | 69.28 | 69.18 | no: below base, above both shuffles |
| math | 68.89 | 69.67 | 69.01 | 69.11 | no: below base and both shuffles |
| agentic | 69.57 | 69.67 | 69.68 | 69.53 | no: below base and shuffle 0 |

None of the three capabilities adds signal in this shape.
- **Reasoning** places its labels better than chance (+0.2 over the shuffles), but
  that doesn't pay for moving cells off 0.08.
- **Math** does no better than random labels.
- **Agentic** does no better than random labels. Shuffle 0 even edges the base, which
  is noise.

IF remains the only capability whose GH evidence beats its own shuffles and the
structure baseline. That is a statement about where the evidence is read, not where
the teachers were distilled: the IF evidence's gain is mostly teacher-level (see
"Which teacher, not which capability" above).
