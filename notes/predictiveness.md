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

## Results

(filled in after the runs)
