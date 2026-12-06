# Clustering without a base model

Per family, on the same cached slices: (1) cosine between (student − mean of all students in the family), and (2) plain Euclidean distance between students' raw slices. Both are compared with the earlier base-referenced grouping: clusters = average-linkage at cosine ≥ 0.9, sub-groups = complete-linkage at cosine ≥ 0.98. All 43 students are included; the three identical-to-base students count as their own group. CPU only; no Hugging Face requests; no submissions.

- Mean-centred cosines are grouped with the same thresholds (0.9 and 0.98).
- Distances have no natural threshold, so the distance tree (average linkage) is cut into the same number of groups as the base-referenced version and the memberships compared.
## Answer

- **Raw distances reproduce the base-referenced grouping.** All clusters come out the same in all five families, and all sub-groups in four of them, including all 9 groups of the 22 Gemma 4 Unified students. The grouping does not depend on having the right base.
- **One near-tie in Gemma 4 31B at sub-group level.** Distance puts `bf24beec` with `13b7febb` and `7713b7e2`, and separates `379dbc2a` from `d3b3835d` and `f1a05bbd`. The two competing merges are almost level (average distance 0.00255 against 0.00267 of the base norm), and in both trios one student sits between the other two, so this is a tie breaking the other way, not a different structure.
- **Mean-centred cosines agree on who is near whom, but the old thresholds do not carry over.** Every student's nearest neighbour is in the same base-referenced cluster under both base-free measures (32 of 32 students that have a cluster-mate), and for the Gemma 4 Unified family in the same sub-group (21 of 21). But cosines are compressed inside clusters and strongly negative between them, so cutting at 0.9 and 0.98 splits groups: see the changes listed below.
- **Why centring distorts:** the family mean is not a neutral point. It sits between the clusters, weighted by how many students each has, so it removes most of what cluster-mates share and exaggerates their differences. With 3 to 8 students the effect is large (in the 3-student Llama family every centred cosine is negative).

### Students whose group changes

| Measure | Level | Family | Change |
|---|---|---|---|
| Distance | sub-group | Gemma 4 31B | `bf24beec` joins `13b7febb`, `7713b7e2`; `379dbc2a` splits from `d3b3835d`, `f1a05bbd` (near-tie) |
| Mean-centred cosine | cluster (0.9) | Gemma 4 Unified | the `378bfb1c` cluster splits into {`378bfb1c`, `9870ba1a`} and the other 9; the `d0f25bd6` cluster is unchanged |
| Mean-centred cosine | cluster (0.9) | gpt_oss | `397bf05a`, `4664657d`, `5ea7dcfd` no longer reach 0.9 with each other (0.72 to 0.88) and become singletons |
| Mean-centred cosine | sub-group (0.98) | Gemma 4 31B | both sub-groups break up: `13b7febb`/`7713b7e2` separate (0.97), `f1a05bbd` leaves `d3b3835d`/`379dbc2a` (0.96 with `379dbc2a`) |
| Mean-centred cosine | sub-group (0.98) | Gemma 4 Unified | 9 groups become 14: `d0f25bd6`, `5ba3ff6b`, `c6777ca8`, `e1242b3c`, `7bb2dbb1`, `fa705e29` become singletons; the pairs `038c3edb`/`a39835e0`, `378bfb1c`/`9870ba1a`, `b38a459a`/`c65c6abf` survive |
| Mean-centred cosine | sub-group (0.98) | gpt_oss | `397bf05a`/`4664657d` separate (0.88) |

No change under either measure: apertus1p5 and Llama 70B (all levels), and every family's clusters under distance.


## Summary

| Family | Students | Base-referenced clusters / sub-groups | Distance: clusters | Distance: sub-groups | Mean-centred: clusters | Mean-centred: sub-groups | Nearest neighbour in same base-referenced cluster (distance, mean-centred) |
|---|---|---|---|---|---|---|---|
| Gemma 4 31B | 8 | 4 / 5 | same | 6 students change | same | 5 students change | 6/6, 6/6 |
| Gemma 4 Unified | 22 | 3 / 9 | same | same | 11 students change | 15 students change | 21/21, 21/21 |
| gpt_oss | 5 | 3 / 4 | same | same | 3 students change | 2 students change | 3/3, 3/3 |
| apertus1p5 | 5 | 4 / 4 | same | same | same | same | 2/2, 2/2 |
| Llama 70B | 3 | 3 / 3 | same | same | same | same | – |

## Gemma 4 31B (8 students)

- Base-referenced clusters: {`13b7febb`, `7713b7e2`, `bf24beec`}; {`379dbc2a`, `d3b3835d`, `f1a05bbd`}; {`f1321ca9`}; {`fc7a68f0`}
- Base-referenced sub-groups: {`13b7febb`, `7713b7e2`}; {`379dbc2a`, `d3b3835d`, `f1a05bbd`}; {`bf24beec`}; {`f1321ca9`}; {`fc7a68f0`}
- **Distance, cut to 4 clusters:** identical.
- **Distance, cut to 5 sub-groups:** differs: {`13b7febb`, `7713b7e2`, `bf24beec`}; {`379dbc2a`}; {`d3b3835d`, `f1a05bbd`}; {`f1321ca9`}; {`fc7a68f0`}. Students whose group changes: `13b7febb`, `379dbc2a`, `7713b7e2`, `bf24beec`, `d3b3835d`, `f1a05bbd`.
- **Mean-centred cosine, clusters at 0.9:** identical.
- **Mean-centred cosine, sub-groups at 0.98:** differs: {`13b7febb`}; {`379dbc2a`, `d3b3835d`}; {`7713b7e2`}; {`bf24beec`}; {`f1321ca9`}; {`f1a05bbd`}; {`fc7a68f0`}. Students whose group changes: `13b7febb`, `379dbc2a`, `7713b7e2`, `d3b3835d`, `f1a05bbd`.
- Mean-centred cosine inside base-referenced clusters: 0.94 to 0.98; between them: -0.86 to 0.68.
- Rank agreement with base-referenced cosine over all pairs of non-identical students (Spearman): mean-centred cosine 0.65, distance 0.77.

Mean-centred cosine:

| | f1321ca9 | fc7a68f0 | d3b3835d | 13b7febb | 7713b7e2 | bf24beec | f1a05bbd | 379dbc2a |
|---|---|---|---|---|---|---|---|---|
| **f1321ca9** | 1 | 0.68 | -0.53 | 0.10 | 0.09 | 0.08 | -0.52 | -0.53 |
| **fc7a68f0** | 0.68 | 1 | -0.52 | 0.08 | 0.07 | 0.06 | -0.51 | -0.52 |
| **d3b3835d** | -0.53 | -0.52 | 1 | -0.86 | -0.86 | -0.84 | 0.98 | 0.98 |
| **13b7febb** | 0.10 | 0.08 | -0.86 | 1 | 0.97 | 0.94 | -0.85 | -0.85 |
| **7713b7e2** | 0.09 | 0.07 | -0.86 | 0.97 | 1 | 0.97 | -0.85 | -0.85 |
| **bf24beec** | 0.08 | 0.06 | -0.84 | 0.94 | 0.97 | 1 | -0.84 | -0.84 |
| **f1a05bbd** | -0.52 | -0.51 | 0.98 | -0.85 | -0.85 | -0.84 | 1 | 0.96 |
| **379dbc2a** | -0.53 | -0.52 | 0.98 | -0.85 | -0.85 | -0.84 | 0.96 | 1 |

Distance, as a fraction of the family's largest pairwise distance:

| | f1321ca9 | fc7a68f0 | d3b3835d | 13b7febb | 7713b7e2 | bf24beec | f1a05bbd | 379dbc2a |
|---|---|---|---|---|---|---|---|---|
| **f1321ca9** | 0 | 0.37 | 0.88 | 0.60 | 0.61 | 0.62 | 0.87 | 0.89 |
| **fc7a68f0** | 0.37 | 0 | 0.90 | 0.63 | 0.64 | 0.65 | 0.90 | 0.91 |
| **d3b3835d** | 0.88 | 0.90 | 0 | 0.98 | 0.99 | 0.99 | 0.11 | 0.11 |
| **13b7febb** | 0.60 | 0.63 | 0.98 | 0 | 0.11 | 0.16 | 0.97 | 0.99 |
| **7713b7e2** | 0.61 | 0.64 | 0.99 | 0.11 | 0 | 0.11 | 0.98 | 0.99 |
| **bf24beec** | 0.62 | 0.65 | 0.99 | 0.16 | 0.11 | 0 | 0.99 | 1.00 |
| **f1a05bbd** | 0.87 | 0.90 | 0.11 | 0.97 | 0.98 | 0.99 | 0 | 0.17 |
| **379dbc2a** | 0.89 | 0.91 | 0.11 | 0.99 | 0.99 | 1.00 | 0.17 | 0 |

## Gemma 4 Unified (22 students)

- Base-referenced clusters: {`038c3edb`, `378bfb1c`, `536a635e`, `5ba3ff6b`, `7d6c3686`, `81ae97f2`, `9870ba1a`, `9c7723b2`, `a39835e0`, `c6777ca8`, `c7d39256`}; {`1332faaf`}; {`3ebcc2a7`, `5ca812ab`, `7bb2dbb1`, `b38a459a`, `c65c6abf`, `d0f25bd6`, `db5bb7db`, `e1242b3c`, `fa705e29`, `fcc75b6a`}
- Base-referenced sub-groups: {`038c3edb`, `a39835e0`}; {`1332faaf`}; {`378bfb1c`, `9870ba1a`}; {`3ebcc2a7`, `5ca812ab`, `d0f25bd6`}; {`536a635e`, `5ba3ff6b`, `c7d39256`}; {`7bb2dbb1`, `fa705e29`}; {`7d6c3686`, `81ae97f2`, `9c7723b2`, `c6777ca8`}; {`b38a459a`, `c65c6abf`}; {`db5bb7db`, `e1242b3c`, `fcc75b6a`}
- **Distance, cut to 3 clusters:** identical.
- **Distance, cut to 9 sub-groups:** identical.
- **Mean-centred cosine, clusters at 0.9:** differs: {`038c3edb`, `536a635e`, `5ba3ff6b`, `7d6c3686`, `81ae97f2`, `9c7723b2`, `a39835e0`, `c6777ca8`, `c7d39256`}; {`1332faaf`}; {`378bfb1c`, `9870ba1a`}; {`3ebcc2a7`, `5ca812ab`, `7bb2dbb1`, `b38a459a`, `c65c6abf`, `d0f25bd6`, `db5bb7db`, `e1242b3c`, `fa705e29`, `fcc75b6a`}. Students whose group changes: `038c3edb`, `378bfb1c`, `536a635e`, `5ba3ff6b`, `7d6c3686`, `81ae97f2`, `9870ba1a`, `9c7723b2`, `a39835e0`, `c6777ca8`, `c7d39256`.
- **Mean-centred cosine, sub-groups at 0.98:** differs: {`038c3edb`, `a39835e0`}; {`1332faaf`}; {`378bfb1c`, `9870ba1a`}; {`3ebcc2a7`, `5ca812ab`}; {`536a635e`, `c7d39256`}; {`5ba3ff6b`}; {`7bb2dbb1`}; {`7d6c3686`, `81ae97f2`, `9c7723b2`}; {`b38a459a`, `c65c6abf`}; {`c6777ca8`}; {`d0f25bd6`}; {`db5bb7db`, `fcc75b6a`}; {`e1242b3c`}; {`fa705e29`}. Students whose group changes: `3ebcc2a7`, `536a635e`, `5ba3ff6b`, `5ca812ab`, `7bb2dbb1`, `7d6c3686`, `81ae97f2`, `9c7723b2`, `c6777ca8`, `c7d39256`, `d0f25bd6`, `db5bb7db`, `e1242b3c`, `fa705e29`, `fcc75b6a`.
- Mean-centred cosine inside base-referenced clusters: 0.86 to 0.99; between them: -0.96 to 0.19.
- Rank agreement with base-referenced cosine over all pairs of non-identical students (Spearman): mean-centred cosine 0.90, distance 0.96.

## gpt_oss (5 students)

- Base-referenced clusters: {`397bf05a`, `4664657d`, `5ea7dcfd`}; {`9e85d3ec`}; {`d1372712`}
- Base-referenced sub-groups: {`397bf05a`, `4664657d`}; {`5ea7dcfd`}; {`9e85d3ec`}; {`d1372712`}
- **Distance, cut to 3 clusters:** identical.
- **Distance, cut to 4 sub-groups:** identical.
- **Mean-centred cosine, clusters at 0.9:** differs: {`397bf05a`}; {`4664657d`}; {`5ea7dcfd`}; {`9e85d3ec`}; {`d1372712`}. Students whose group changes: `397bf05a`, `4664657d`, `5ea7dcfd`.
- **Mean-centred cosine, sub-groups at 0.98:** differs: {`397bf05a`}; {`4664657d`}; {`5ea7dcfd`}; {`9e85d3ec`}; {`d1372712`}. Students whose group changes: `397bf05a`, `4664657d`.
- Mean-centred cosine inside base-referenced clusters: 0.72 to 0.88; between them: -0.91 to 0.72.
- Rank agreement with base-referenced cosine over all pairs of non-identical students (Spearman): mean-centred cosine 0.89, distance 1.00.

Mean-centred cosine:

| | 5ea7dcfd | 397bf05a | 9e85d3ec | d1372712 | 4664657d |
|---|---|---|---|---|---|
| **5ea7dcfd** | 1 | 0.85 | -0.86 | -0.83 | 0.72 |
| **397bf05a** | 0.85 | 1 | -0.91 | -0.89 | 0.88 |
| **9e85d3ec** | -0.86 | -0.91 | 1 | 0.72 | -0.87 |
| **d1372712** | -0.83 | -0.89 | 0.72 | 1 | -0.86 |
| **4664657d** | 0.72 | 0.88 | -0.87 | -0.86 | 1 |

Distance, as a fraction of the family's largest pairwise distance:

| | 5ea7dcfd | 397bf05a | 9e85d3ec | d1372712 | 4664657d |
|---|---|---|---|---|---|
| **5ea7dcfd** | 0 | 0.20 | 0.95 | 0.87 | 0.30 |
| **397bf05a** | 0.20 | 0 | 0.98 | 0.89 | 0.19 |
| **9e85d3ec** | 0.95 | 0.98 | 0 | 0.44 | 1.00 |
| **d1372712** | 0.87 | 0.89 | 0.44 | 0 | 0.91 |
| **4664657d** | 0.30 | 0.19 | 1.00 | 0.91 | 0 |

## apertus1p5 (5 students)

- Base-referenced clusters: {`62760775`, `f4d6b90b`}; {`7bfc4833`}; {`9bce30de`}; {`de732cc1`}
- Base-referenced sub-groups: {`62760775`, `f4d6b90b`}; {`7bfc4833`}; {`9bce30de`}; {`de732cc1`}
- **Distance, cut to 4 clusters:** identical.
- **Distance, cut to 4 sub-groups:** identical.
- **Mean-centred cosine, clusters at 0.9:** identical.
- **Mean-centred cosine, sub-groups at 0.98:** identical.
- Mean-centred cosine inside base-referenced clusters: 1.00 to 1.00; between them: -0.86 to 0.60.
- Rank agreement with base-referenced cosine over all pairs of non-identical students (Spearman): mean-centred cosine 0.77, distance 0.83.

Mean-centred cosine:

| | de732cc1 | 9bce30de | 7bfc4833 | 62760775 | f4d6b90b |
|---|---|---|---|---|---|
| **de732cc1** | 1 | 0.60 | -0.01 | -0.86 | -0.86 |
| **9bce30de** | 0.60 | 1 | 0.28 | -0.86 | -0.86 |
| **7bfc4833** | -0.01 | 0.28 | 1 | -0.40 | -0.40 |
| **62760775** | -0.86 | -0.86 | -0.40 | 1 | 1.00 |
| **f4d6b90b** | -0.86 | -0.86 | -0.40 | 1.00 | 1 |

Distance, as a fraction of the family's largest pairwise distance:

| | de732cc1 | 9bce30de | 7bfc4833 | 62760775 | f4d6b90b |
|---|---|---|---|---|---|
| **de732cc1** | 0 | 0.46 | 0.64 | 1.00 | 1.00 |
| **9bce30de** | 0.46 | 0 | 0.39 | 0.80 | 0.80 |
| **7bfc4833** | 0.64 | 0.39 | 0 | 0.62 | 0.62 |
| **62760775** | 1.00 | 0.80 | 0.62 | 0 | 0.02 |
| **f4d6b90b** | 1.00 | 0.80 | 0.62 | 0.02 | 0 |

## Llama 70B (3 students)

- Base-referenced clusters: {`9a2b75d6`}; {`fb32c437`}; {`fe289b95`}
- Base-referenced sub-groups: {`9a2b75d6`}; {`fb32c437`}; {`fe289b95`}
- **Distance, cut to 3 clusters:** identical.
- **Distance, cut to 3 sub-groups:** identical.
- **Mean-centred cosine, clusters at 0.9:** identical.
- **Mean-centred cosine, sub-groups at 0.98:** identical.
- Mean-centred cosine inside base-referenced clusters: no multi-member cluster; between them: -0.81 to -0.21.
- Rank agreement with base-referenced cosine over all pairs of non-identical students (Spearman): mean-centred cosine 0.50, distance 0.50.

Mean-centred cosine:

| | fe289b95 | 9a2b75d6 | fb32c437 |
|---|---|---|---|
| **fe289b95** | 1 | -0.81 | -0.39 |
| **9a2b75d6** | -0.81 | 1 | -0.21 |
| **fb32c437** | -0.39 | -0.21 | 1 |

Distance, as a fraction of the family's largest pairwise distance:

| | fe289b95 | 9a2b75d6 | fb32c437 |
|---|---|---|---|
| **fe289b95** | 0 | 1.00 | 0.73 |
| **9a2b75d6** | 1.00 | 0 | 0.66 |
| **fb32c437** | 0.73 | 0.66 | 0 |

Raw numbers (full matrices for all families): `vector_math/bases/basefree.json`. Scripts: `vector_math/bases/basefree.py`, `write_basefree_md.py`.
