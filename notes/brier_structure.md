# Do the methods add anything once the payload has the right shape?

2026-12-06, dry runs only, all 9 public students per payload. Builder:
`src/experiments/tier2_autoresearch/struct.py`; LOSO: `struct_loso.py`.

## Setup

The score's teacher term uses each teacher's largest cell (`notes/metric.md`), so
the best constant puts q in one cell and r in the other three. The baseline is
`const_IF0.3_r0.08` (IF 0.30, r 0.08) at **64.55**, against 62.39 for flat 0.22.

Every `struct_*` variant has the same shape: one evidence cell per teacher and
r = 0.08 in the other three. Null students (G and H at 0.02) get 0.02 everywhere.
`fe289b95` has flat method rows, so it gets the constant in every variant and its
delta is 0 by construction.

| name part | values |
|---|---|
| source | G = `logit_kl_family`, H = `llm_dna`, GH = mean(G, H), TGH = mean(`ens_tier1`, G, H) |
| evidence | `IF`: the source's IF cell; `mean` / `max`: the teacher's four cells pooled |
| placement | `IF`, or `argmax`: the capability where the source scores that teacher highest |
| calibration | `raw`: the value as is; `kX`: per student, 0.30 + X·(x − mean over teachers x), clipped to [0.02, 0.9]. k = 0 reproduces the baseline cell for cell (checked) |

21 dry runs were used: 18 planned in one batch, then k = 1.5 for G, H and TGH.
k was not extended past the 1.5 asked for, so it was not tuned on public.

## Results

Nulls score 99.91 in every row and are omitted.

| variant | aggregate | Δ vs 64.55 | 378bfb1c | d0f25bd6 | 397bf05a | 5ea7dcfd | fc7a68f0 | d3b3835d | fe289b95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| const_IF0.3_r0.08 (baseline) | 64.55 | 0.00 | 55.5 | 55.5 | 59.2 | 59.2 | 70.4 | 70.3 | 59.2 |
| struct_GH_IF_IF_k1.5 | 69.67 | +5.12 | 62.1 | 64.3 | 69.7 | 73.6 | 70.7 | 72.1 | 59.2 |
| struct_H_IF_IF_k1.5 | 69.20 | +4.65 | 60.2 | 64.1 | 68.8 | 74.6 | 67.4 | 68.7 | 59.2 |
| struct_TGH_IF_IF_k1.5 | 69.18 | +4.63 | 63.1 | 64.0 | 68.4 | 71.5 | 70.8 | 72.7 | 59.2 |
| struct_G_IF_IF_k1.5 | 68.79 | +4.24 | 63.3 | 63.9 | 67.3 | 68.8 | 72.9 | 74.7 | 59.2 |
| struct_GH_IF_IF_k1 | 68.16 | +3.62 | 60.4 | 61.8 | 66.5 | 69.3 | 70.6 | 71.6 | 59.2 |
| struct_GH_IF_IF_raw | 68.07 | +3.53 | 58.9 | 60.5 | 65.8 | 68.7 | 73.2 | 74.3 | 59.2 |
| struct_H_IF_IF_raw | 68.04 | +3.49 | 57.1 | 60.0 | 66.0 | 70.3 | 71.4 | 72.3 | 59.2 |
| struct_TGH_IF_IF_raw | 67.75 | +3.21 | 59.9 | 60.5 | 64.9 | 67.3 | 73.1 | 74.4 | 59.2 |
| struct_G_IF_IF_raw | 67.50 | +2.95 | 60.5 | 60.7 | 64.1 | 65.3 | 74.5 | 76.0 | 59.2 |
| struct_GH_max_IF_raw | 66.80 | +2.25 | 65.8 | 60.6 | 62.0 | 65.1 | 68.5 | 71.3 | 59.2 |
| struct_GH_mean_IF_k1.5 | 66.79 | +2.24 | 63.5 | 61.2 | 62.9 | 64.4 | 68.8 | 71.8 | 59.2 |
| struct_TGH_max_IF_raw | 66.77 | +2.22 | 65.0 | 60.7 | 62.1 | 64.3 | 68.8 | 72.9 | 59.2 |
| struct_GH_IF_IF_k0.5 | 66.45 | +1.91 | 58.2 | 58.9 | 63.0 | 64.5 | 70.5 | 70.9 | 59.2 |
| struct_GH_mean_IF_k1 | 66.15 | +1.61 | 61.1 | 59.6 | 61.9 | 62.8 | 69.4 | 71.4 | 59.2 |
| struct_TGH_mean_IF_raw | 66.06 | +1.51 | 60.8 | 59.1 | 61.1 | 61.6 | 71.7 | 74.3 | 59.2 |
| struct_GH_mean_IF_raw | 65.99 | +1.45 | 59.9 | 58.4 | 61.0 | 62.0 | 71.9 | 73.9 | 59.2 |
| struct_H_mean_IF_raw | 65.89 | +1.34 | 58.5 | 56.5 | 61.1 | 62.8 | 71.7 | 72.7 | 59.2 |
| struct_G_mean_IF_raw | 65.88 | +1.34 | 61.0 | 60.1 | 60.3 | 60.7 | 71.7 | 75.0 | 59.2 |
| struct_TGH_mean_argmax_raw | 65.86 | +1.31 | 59.0 | 57.2 | 61.1 | 61.6 | 71.7 | 74.3 | 59.2 |
| struct_GH_mean_argmax_raw | 65.80 | +1.26 | 58.2 | 56.7 | 61.0 | 62.0 | 71.9 | 73.9 | 59.2 |
| struct_GH_mean_IF_k0.5 | 65.40 | +0.86 | 58.5 | 57.7 | 60.6 | 61.1 | 70.0 | 70.9 | 59.2 |

## Leave-one-student-out

For each of the 7 trained students, the variant (baseline included) with the best
mean per-student score on the other six is picked and scored on the held-out
student. It always picks `struct_GH_IF_IF_k1.5`, except with a 397bf05a/5ea7dcfd
twin held out, when it picks `struct_G_IF_IF_k1.5`.

| held out | pick | score | baseline | gain |
|---|---|---:|---:|---:|
| 378bfb1c | GH_IF_IF_k1.5 | 62.06 | 55.46 | +6.60 |
| d0f25bd6 | GH_IF_IF_k1.5 | 64.26 | 55.46 | +8.80 |
| 397bf05a | G_IF_IF_k1.5 | 67.29 | 59.20 | +8.09 |
| 5ea7dcfd | G_IF_IF_k1.5 | 68.79 | 59.20 | +9.59 |
| fc7a68f0 | GH_IF_IF_k1.5 | 70.71 | 70.37 | +0.34 |
| d3b3835d | GH_IF_IF_k1.5 | 72.12 | 70.30 | +1.82 |
| fe289b95 | GH_IF_IF_k1.5 | 59.20 | 59.20 | 0 (by construction) |

The mean gain is **+5.0 points per student**.

Two checks on that estimate, from the same receipts (`struct_loso.py`):

- The three later k = 1.5 runs (G, H, TGH) were chosen after the first batch had
  been seen. Using only the 18 planned variants, every fold picks
  `struct_GH_IF_IF_k1.5`, for **+6.1**.
- The three pairs 378bfb1c/d0f25bd6, 397bf05a/5ea7dcfd and fc7a68f0/d3b3835d have
  near-identical method rows, so a held-out student's twin sits in its selection
  fold. `--pairs` holds each pair out together. With all 21 variants this gives
  **+5.0** with the same picks. With the 18 planned variants it gives **+4.1**:
  the 397bf05a/5ea7dcfd fold picks `struct_G_IF_IF_raw`, +4.9 and +6.1.

The honest range is +4 to +6 per trained student, with fe289b95 at 0.

## Verdict

The methods add real signal beyond shape. At the baseline's shape and level
(IF mean 0.30, r 0.08), the score rises steadily with the spread the methods are
allowed:

| k | 0 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|
| score | 64.55 | 66.45 | 68.16 | 69.67 |

That is +5.1 at k = 1.5, and the held-out estimate is +5.0 per trained student.
The gain comes from four students in two twin pairs (+6.6 to +9.6). On
fc7a68f0 and d3b3835d it is small (+0.3, +1.8), and H alone hurts there.

The IF cell carries the signal. Pooling across capabilities (mean or max) scores
below the IF cell alone in every comparison. This is not a spread artefact: the
mean-pooled evidence has 0.93 times the IF cell's per-student SD on average, and
`GH_mean_k1.5` (66.79) still trails `GH_IF_k1` (68.16). Argmax placement is no
better than IF placement; the 0.1 to 0.2 difference is within noise.

Against the current `ens_IF_GH` (66.30, other cells 0.22), `struct_GH_IF_IF_raw`
scores 68.07. That gain has two parts. r = 0.08 instead of 0.22 adds +0.3 to +1.8
on each of the six trained students with method rows. The constant fallback lifts
fe289b95 from 55.97 to 59.20.

There are effectively only ~4 independent trained students, so differences under
about 0.5 between sources (GH vs H vs TGH at k = 1.5) are not resolvable. The
score was still rising at k = 1.5, so the methods' raw spread is under-confident.
k was not pushed further, because that would tune on public.

**Best:** `predictions/struct_GH_IF_IF_k1.5.json` (69.67). It holds public rows only.
A private payload needs G and H private IF rows. Students without them fall back
to the constant shape.

Not run: calibrated max-pooling, and k below 1.5 for G, H and TGH alone. Four
dry runs of the 25 are left unspent on purpose. `struct.py` builds public rows
only. A private build must also handle students where only G or only H has a row,
because the GH mean currently fills a missing source with 0.22.

## Family pooling (orchestrator, 2026-12-06 ~00:50 UTC; pre-registered lam 0.5 primary, 0.3 check; 2 dry runs)

Each student's IF evidence was shrunk toward the mean evidence of its base family, over the
public and private students that have evidence, then calibrated as in struct_GH_IF_IF_k1.5
(script `src/experiments/tier2_autoresearch/family_pool.py`; lam 0 reproduces the base exactly).

| variant | public | 378bfb1c | d0f25bd6 | 397bf05a | 5ea7dcfd | fc7a68f0 | d3b3835d |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (lam 0) | 69.67 | 62.1 | 64.3 | 69.7 | 73.6 | 70.7 | 72.1 |
| lam 0.3 | 69.59 | 61.2 | 62.6 | 70.3 | 73.1 | 71.3 | 72.3 |
| lam 0.5 | 69.51 | 60.5 | 61.4 | 70.7 | 72.7 | 71.6 | 72.3 |

Not adopted. Pooling lowers the Gemma-12B students (pulled toward the private 12B consensus),
which argues their signal is partly student-specific, and helps Gemma-31B by under 1 point,
too little on 2 students to select on.
