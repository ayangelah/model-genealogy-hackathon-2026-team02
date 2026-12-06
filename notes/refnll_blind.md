# Teammates' dataset reference NLL under the blind battery (pre-registered 2026-12-06 ~01:00 UTC)

Evidence: `categories[student][cap]["mean_nll_drop"]` from
`src/experiments/dataset_reference_nll/results/nll_softmax.json` (reference-minus-student mean
completion NLL on 20 teacher responses per dataset, 2 datasets per capability). No other field of
that file is read: it also holds answer-key targets. Same blind rules as notes/predictiveness.md:
whole payloads on all 9 public students, no cell probes, nothing fitted to receipts. Null students
1332faaf and f1321ca9 stay at 0.02 in every variant.

Transform (the shape from notes/brier_structure.md): per student and capability, z = standardised
NLL drop over the 8 teachers; the teacher's evidence cell = 0.30 + s*z clipped to [0.02, 0.9]; every
other cell 0.08. s plays the role of k (G/H at k=1.5 have a spread of roughly 0.1).

Planned runs (at most 40 dry runs):
1. IF evidence in IF: s = 0.05, 0.10, 0.15.
2. Each capability's evidence in its own capability, the other three at 0.08: reasoning, math,
   agentic at s = 0.10 (with 1, one per capability).
3. All four capabilities at once, each in its own cell (s = 0.10): one run. The max term then
   takes each teacher's highest cell.
4. Pooled: mean z over the four capabilities, placed in IF (s = 0.10): one run.
5. Within-student teacher-label shuffles, 20 seeds (0-19), for the best of 1-4.
6. Teacher-average prior: each trained row replaced by the mean of the 7 trained rows, for the
   same variant.
7. Combination with G and H on IF: z = mean(z_GH, z_ref), cell = 0.30 + s*z with s = 0.10 and 0.15;
   z_GH is the standardised mean of G and H IF evidence. fe289b95 (no G/H) uses ref alone.
8. Agreement (no dry runs): per student, Spearman of ref IF z against G IF and H IF.
9. Leave-one-student-out over the variants in 1-4 and 7, against the 0.30/0.08 constant
   (64.55) and against struct_GH_IF_IF_k1.5 (69.67).
