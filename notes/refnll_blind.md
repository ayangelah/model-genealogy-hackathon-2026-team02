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

## Results (2026-12-06 ~01:15 UTC)

Baselines: constant 0.30/0.08 = 64.55; struct_GH_IF_IF_k1.5 (G+H) = 69.67. Per-student columns
are public dry-run student scores; nulls are 99.91 throughout.

| variant | public | 378bfb1c | d0f25bd6 | 397bf05a | 5ea7dcfd | fc7a68f0 | d3b3835d | fe289b95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| constant 0.30/0.08 | 64.55 | 55.5 | 55.5 | 59.2 | 59.2 | 70.4 | 70.3 | 59.2 |
| ref IF, s 0.05 | 67.36 | 61.5 | 53.2 | 63.1 | 63.3 | 67.0 | 68.2 | 63.9 |
| ref IF, s 0.10 | 69.46 | 66.7 | 50.2 | 66.2 | 66.6 | 62.9 | 65.3 | 67.8 |
| ref IF, s 0.15 | 70.93 | 71.0 | 49.5 | 68.5 | 69.1 | 58.1 | 61.6 | 70.9 |
| ref reasoning only, s 0.10 | 67.74 | 63.5 | 50.1 | 57.8 | 58.1 | 69.7 | 70.8 | 69.6 |
| ref math only, s 0.10 | 69.30 | 60.7 | 53.5 | 63.5 | 63.9 | 70.4 | 71.5 | 68.2 |
| ref agentic only, s 0.10 | 68.15 | 61.8 | 52.9 | 65.4 | 65.8 | 68.6 | 71.0 | 63.2 |
| ref all four caps, s 0.10 | 68.67 | 68.7 | 52.1 | 62.8 | 63.2 | 61.1 | 64.0 | 68.7 |
| ref pooled into IF, s 0.10 | 69.24 | 64.1 | 52.9 | 63.5 | 64.0 | 68.5 | 70.2 | 68.0 |
| teacher-average prior (ref IF s 0.15) | 66.03 | 66.7 | 48.5 | 58.2 | 58.2 | 63.8 | 63.7 | 67.0 |
| ref + G/H on IF, s 0.10 | 71.11 | 64.5 | 57.1 | 68.5 | 69.2 | 67.4 | 71.0 | 67.8 |
| ref + G/H on IF, s 0.15 | 73.51 | 68.2 | 57.1 | 72.2 | 73.3 | 65.3 | 70.9 | 70.9 |
| exploratory: ref IF minus teacher average, s 0.15 | 69.96 | 62.7 | 58.3 | 73.0 | 72.7 | 58.1 | 65.2 | 63.0 |
| selected after the above: family rule (`refmix`) | 74.31 | 68.2 | 57.1 | 72.2 | 73.3 | 73.4 | 77.3 | 70.9 |

**Shuffle null (ref IF, s 0.15, 20 seeds):** shuffles score 61.55 ± 2.46 (max 66.80); the real
70.93 beats all 20 (p = 1/21). Per student, real against shuffle mean: 378bfb1c 71.0 vs 54.5
(p 0.05), 397bf05a 68.5 vs 55.7 (0.14), 5ea7dcfd 69.1 vs 57.3 (0.19), fe289b95 70.9 vs 56.8 (0.10),
d0f25bd6 49.5 vs 53.8 (0.76), d3b3835d 61.6 vs 67.6 (0.90), fc7a68f0 58.1 vs 65.4 (1.00). On the
Gemma-31B pair the real rows are worse than random, as H's were.

**Teacher-average prior:** 66.03, so the per-student part is worth about +4.9 over the
teacher-global part. Ref's top IF teacher is inkling for 5 of 7 students; removing each teacher's
average (exploratory) lowers the aggregate to 69.96, helping gpt-oss and d0f25bd6 and hurting
378bfb1c and fe289b95, so part of the teacher-global component looks real.

**Agreement:** Spearman of ref IF with G IF / H IF: 378bfb1c +0.14/+0.26, d0f25bd6 +0.31/+0.29,
397bf05a +0.29/+0.21, 5ea7dcfd +0.57/+0.62, fc7a68f0 0.00/+0.12, d3b3835d −0.43/−0.07. The three
methods agree where all of them work, and not on Gemma-31B.

**Leave-one-out selection** (`refnll_loso.py`, variants 1-4 and 7 plus both baselines, selection on
the unweighted mean of per-student scores): +5.3 per student over the constant; −0.8 per student
against struct_GH_IF_IF_k1.5. The aggregate gain (73.51 against 69.67) is larger than the
per-student mean because the score weights students with more distilled cells more heavily, and
ref + G/H wins on exactly those (378bfb1c, gpt-oss, fe289b95) while losing on d0f25bd6 and fc7a68f0.
Leave-pair-out gives the same numbers.

**Family rule (`refmix`, chosen after seeing all of the above, so 74.31 is in-sample):** Gemma-12B
and gpt-oss use mean(z_GH, z_ref); Llama-70B uses ref (only source); Gemma-31B uses G alone
(constant without G); Apertus gets the constant. Every trained public student beats the constant
under it (+1.6 to +14.1). `predictions/proposed_refmix.json` (43 students, not sent) applies the
same rule to private students: 19 Gemma-12B ref+GH, 3 gpt-oss and 2 Llama-70B ref only, 2
Gemma-31B G only, 3 Gemma-31B and 4 Apertus constant, de732cc1 0.02.

Private ref evidence comes from the teammates' finished private run
(`/home/team02/clay-dataset-reference-nll/2026-12-05-private-20-v1/rankings.json`, read-only;
IF = mean of the ifeval and tuluif `mean_nll_drop`); the extract sits in
`outputs/tier2_autoresearch/refnll/private_if.json` (gitignored). That file holds no answer keys.

## Teammates' category shadows on top of refmix (2026-12-06 ~01:20 UTC)

`category_shadows/results/attribution.json` has NNLS shadow-attribution weights for the two public
Gemma-12B students only (no private students, no other bases yet). `shadow_mix.py` swaps them into
refmix's IF rows for that pair, all other rows unchanged (refmix 74.31: 378bfb1c 68.2, d0f25bd6 57.1):

| variant | public | 378bfb1c | d0f25bd6 |
|---|---:|---:|---:|
| shadow IFEval weights alone | 73.72 | 66.4 | 49.6 |
| mean(z shadow, refmix z) | 74.15 | 68.5 | 53.9 |

Neither beats refmix; shadows are not added to the proposal.
