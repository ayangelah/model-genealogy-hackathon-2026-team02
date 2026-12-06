# Leftover vectors of the 16 variant students

Leftover = a student's delta minus its least-squares multiple of its public neighbour's delta (neighbour `d0f25bd6` or `378bfb1c`), on the 5 cached slices. Cosines are between leftovers. Sub-group letters are those in `variants.md`. Cached slices only; CPU; no Hugging Face requests; no submissions.

## Answer

- **One pairing stands out: sub-group D of each cluster.** `b38a459a`, `c65c6abf` (near `d0f25bd6`) and `038c3edb`, `a39835e0` (near `378bfb1c`) have leftover cosines of 0.35 to 0.38 with each other, against 0.17 to 0.27 for either D group with the other cluster's B and C. After removing the part shared by a whole cluster, the two D groups are at 0.42.
- **B and C show a weaker, crossed pairing.** Before centring the margins are too small to call: `d0f25bd6`/B is at 0.37 with `378bfb1c`/C and 0.33 with B; `d0f25bd6`/C is at 0.36 with `378bfb1c`/B and 0.32 with C. After centring the cross pattern is clearer: `d0f25bd6`/B with `378bfb1c`/C is +0.30 (against +0.08 with B), and `d0f25bd6`/C with `378bfb1c`/B is +0.28 (against +0.04 with C). Both are negative with D. Treat this as suggestive: with three sub-groups per cluster, centring forces some positive and some negative values.
- **The pairing is partial, not a copy.** Even the D–D cosine is far below what leftovers reach inside one sub-group (0.79 to 0.98). It fits "a similar change applied to both recipes" but does not show the change is the same.

## Leftover cosine matrix (16 × 16)

Row and column labels: cluster initial / sub-group, then student. `d0` = near `d0f25bd6`, `37` = near `378bfb1c`.

| | 37-B 7d6c | 37-B 81ae | 37-B 9c77 | 37-B c677 | 37-C 536a | 37-C 5ba3 | 37-C c7d3 | 37-D 038c | 37-D a398 | d0-B db5b | d0-B e124 | d0-B fcc7 | d0-C 7bb2 | d0-C fa70 | d0-D b38a | d0-D c65c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **37-B `7d6c3686`** | 1 | 0.91 | 0.98 | 0.75 | 0.64 | 0.70 | 0.67 | 0.53 | 0.55 | 0.32 | 0.33 | 0.30 | 0.31 | 0.36 | 0.19 | 0.18 |
| **37-B `81ae97f2`** | 0.91 | 1 | 0.94 | 0.82 | 0.70 | 0.77 | 0.73 | 0.58 | 0.61 | 0.34 | 0.36 | 0.32 | 0.34 | 0.40 | 0.20 | 0.19 |
| **37-B `9c7723b2`** | 0.98 | 0.94 | 1 | 0.77 | 0.66 | 0.72 | 0.69 | 0.55 | 0.57 | 0.32 | 0.34 | 0.31 | 0.32 | 0.37 | 0.19 | 0.18 |
| **37-B `c6777ca8`** | 0.75 | 0.82 | 0.77 | 1 | 0.72 | 0.79 | 0.75 | 0.70 | 0.74 | 0.33 | 0.34 | 0.31 | 0.42 | 0.33 | 0.24 | 0.23 |
| **37-C `536a635e`** | 0.64 | 0.70 | 0.66 | 0.72 | 1 | 0.91 | 0.96 | 0.51 | 0.53 | 0.36 | 0.38 | 0.34 | 0.30 | 0.31 | 0.17 | 0.17 |
| **37-C `5ba3ff6b`** | 0.70 | 0.77 | 0.72 | 0.79 | 0.91 | 1 | 0.95 | 0.56 | 0.59 | 0.39 | 0.42 | 0.37 | 0.33 | 0.35 | 0.19 | 0.19 |
| **37-C `c7d39256`** | 0.67 | 0.73 | 0.69 | 0.75 | 0.96 | 0.95 | 1 | 0.53 | 0.56 | 0.37 | 0.39 | 0.35 | 0.31 | 0.33 | 0.18 | 0.18 |
| **37-D `038c3edb`** | 0.53 | 0.58 | 0.55 | 0.70 | 0.51 | 0.56 | 0.53 | 1 | 0.95 | 0.21 | 0.22 | 0.19 | 0.26 | 0.21 | 0.36 | 0.35 |
| **37-D `a39835e0`** | 0.55 | 0.61 | 0.57 | 0.74 | 0.53 | 0.59 | 0.56 | 0.95 | 1 | 0.22 | 0.23 | 0.20 | 0.27 | 0.22 | 0.38 | 0.36 |
| **d0-B `db5bb7db`** | 0.32 | 0.34 | 0.32 | 0.33 | 0.36 | 0.39 | 0.37 | 0.21 | 0.22 | 1 | 0.95 | 0.96 | 0.73 | 0.71 | 0.50 | 0.48 |
| **d0-B `e1242b3c`** | 0.33 | 0.36 | 0.34 | 0.34 | 0.38 | 0.42 | 0.39 | 0.22 | 0.23 | 0.95 | 1 | 0.89 | 0.77 | 0.75 | 0.52 | 0.50 |
| **d0-B `fcc75b6a`** | 0.30 | 0.32 | 0.31 | 0.31 | 0.34 | 0.37 | 0.35 | 0.19 | 0.20 | 0.96 | 0.89 | 1 | 0.69 | 0.67 | 0.47 | 0.45 |
| **d0-C `7bb2dbb1`** | 0.31 | 0.34 | 0.32 | 0.42 | 0.30 | 0.33 | 0.31 | 0.26 | 0.27 | 0.73 | 0.77 | 0.69 | 1 | 0.79 | 0.68 | 0.65 |
| **d0-C `fa705e29`** | 0.36 | 0.40 | 0.37 | 0.33 | 0.31 | 0.35 | 0.33 | 0.21 | 0.22 | 0.71 | 0.75 | 0.67 | 0.79 | 1 | 0.55 | 0.53 |
| **d0-D `b38a459a`** | 0.19 | 0.20 | 0.19 | 0.24 | 0.17 | 0.19 | 0.18 | 0.36 | 0.38 | 0.50 | 0.52 | 0.47 | 0.68 | 0.55 | 1 | 0.96 |
| **d0-D `c65c6abf`** | 0.18 | 0.19 | 0.18 | 0.23 | 0.17 | 0.19 | 0.18 | 0.35 | 0.36 | 0.48 | 0.50 | 0.45 | 0.65 | 0.53 | 0.96 | 1 |

## Sub-group block means

Mean leftover cosine between members of two sub-groups (range in brackets).

| | 378bfb1c / B | 378bfb1c / C | 378bfb1c / D | d0f25bd6 / B | d0f25bd6 / C | d0f25bd6 / D |
|---|---|---|---|---|---|---|
| **378bfb1c / B** | 0.86 (0.75–0.98) | 0.71 (0.64–0.79) | 0.60 (0.53–0.74) | 0.33 (0.30–0.36) | 0.36 (0.31–0.42) | 0.20 (0.18–0.24) |
| **378bfb1c / C** | 0.71 (0.64–0.79) | 0.94 (0.91–0.96) | 0.55 (0.51–0.59) | 0.37 (0.34–0.42) | 0.32 (0.30–0.35) | 0.18 (0.17–0.19) |
| **378bfb1c / D** | 0.60 (0.53–0.74) | 0.55 (0.51–0.59) | 0.95 (0.95–0.95) | 0.21 (0.19–0.23) | 0.24 (0.21–0.27) | 0.36 (0.35–0.38) |
| **d0f25bd6 / B** | 0.33 (0.30–0.36) | 0.37 (0.34–0.42) | 0.21 (0.19–0.23) | 0.93 (0.89–0.96) | 0.72 (0.67–0.77) | 0.49 (0.45–0.52) |
| **d0f25bd6 / C** | 0.36 (0.31–0.42) | 0.32 (0.30–0.35) | 0.24 (0.21–0.27) | 0.72 (0.67–0.77) | 0.79 (0.79–0.79) | 0.60 (0.53–0.68) |
| **d0f25bd6 / D** | 0.20 (0.18–0.24) | 0.18 (0.17–0.19) | 0.36 (0.35–0.38) | 0.49 (0.45–0.52) | 0.60 (0.53–0.68) | 0.96 (0.96–0.96) |

- Inside a sub-group: 0.79 to 0.98.
- Between sub-groups of the same cluster: 0.45 to 0.79. Every variant in a cluster shares part of its leftover, which is what one would see if the public student itself differs from all of them in a common way.
- Across clusters: 0.17 to 0.42, median 0.32. Raw deltas of unrelated students in this family already sit near 0.2, so much of this is the general floor.

## Cross-cluster comparison after removing each cluster's common part

For each cluster, the mean leftover of each sub-group minus the average of the three sub-group means. Because the three centred vectors of a cluster sum to zero, a positive value with one sub-group forces negative values elsewhere; read the pattern, not the magnitudes.

| | 378bfb1c / B | 378bfb1c / C | 378bfb1c / D |
|---|---|---|---|
| **d0f25bd6 / B** | +0.07 | +0.30 | -0.32 |
| **d0f25bd6 / C** | +0.28 | +0.04 | -0.24 |
| **d0f25bd6 / D** | -0.23 | -0.29 | +0.42 |

## Where the D–D similarity sits

Mean leftover cosine per slice, across clusters:

| Pair of sub-groups | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|
| d0f25bd6 / B with 378bfb1c / B | 0.01 | 0.17 | 0.39 | 0.43 | 0.18 |
| d0f25bd6 / B with 378bfb1c / C | -0.01 | 0.17 | 0.45 | 0.48 | 0.23 |
| d0f25bd6 / B with 378bfb1c / D | -0.00 | 0.12 | 0.27 | 0.22 | 0.14 |
| d0f25bd6 / C with 378bfb1c / B | 0.01 | 0.18 | 0.42 | 0.47 | 0.23 |
| d0f25bd6 / C with 378bfb1c / C | -0.00 | 0.15 | 0.38 | 0.44 | 0.18 |
| d0f25bd6 / C with 378bfb1c / D | 0.01 | 0.13 | 0.30 | 0.27 | 0.16 |
| d0f25bd6 / D with 378bfb1c / B | -0.01 | 0.15 | 0.25 | 0.19 | 0.16 |
| d0f25bd6 / D with 378bfb1c / C | -0.01 | 0.14 | 0.23 | 0.17 | 0.13 |
| d0f25bd6 / D with 378bfb1c / D | **-0.00** | **0.24** | **0.42** | **0.37** | **0.45** |

- The D–D pair is highest of the nine on the embedding slice (0.45 against 0.13 to 0.23) and on the layer-24 `q_proj` slice.
- On layer-0 `q_proj` every cross-cluster pair is at zero.

## Limits

- Five slices, one per depth. The leftovers are 5% to 11% of each delta, so these cosines describe a small part of the weight change.
- The three students matched at 0.98 or above are left out, as asked.
- A shared leftover direction could come from a shared recipe change or from something else common to the two sets of runs; these slices cannot tell which.

Raw numbers: `vector_math/bases/leftovers.json`. Scripts: `vector_math/bases/leftovers.py`, `leftovers_centred.py`.
