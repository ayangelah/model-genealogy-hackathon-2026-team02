# Variants inside the two Gemma 4 Unified clusters

All 21 non-identical Gemma 4 Unified (12B) students: public `d0f25bd6` with 9 private neighbours, and public `378bfb1c` with 10. Delta = student − `google/gemma-4-12B-it` on the 5 cached slices (8,978,432 values). Cached slices only; no GPU, no Hugging Face requests, no submissions.

## Summary

- **Sub-groups exist.** Each cluster splits into 4 sub-groups whose members agree at 0.98 or above. Only one sub-group per cluster contains the public student.
- **No borrowing signal.** In the two-anchor fit, the coefficient on the other cluster's public student is between −0.016 and 0.000 for every private student. Adding it explains nothing extra.
- **Same size.** Every private student's delta is within 2.5% of its public neighbour's in norm.
- **Where they differ.** The last-layer `o_proj` slice is the least similar slice for all 16 students in the 0.94–0.98 band and holds 16–19% of the difference, against about 10% of the delta. The mid-layer slices carry roughly their proportional share. In the `378bfb1c` cluster the layer-0 `q_proj` slice is also over-represented (6–7% of the difference against 4% of the delta). The three ≥ 0.98 matches differ in one more way: their embedding slice is almost unchanged.
- **Limit of the fit.** Earlier, two students with the same teacher at different doses had nearly orthogonal deltas (cosine 0.145). So a borrowed teacher would not necessarily show up as a raised coefficient; the null result in the fit is weak evidence against borrowing, not proof.

## Cluster around `d0f25bd6` (9 private students)

### 1. Sub-groups at cosine ≥ 0.98

| Sub-group | Members (`*` = public) | Lowest cosine inside | Cosine to `d0f25bd6` |
|---|---|---|---|
| A | `d0f25bd6*`, `3ebcc2a7`, `5ca812ab` | 0.988 | contains it; others 0.988 to 0.994 |
| B | `e1242b3c`, `db5bb7db`, `fcc75b6a` | 0.989 | 0.942 to 0.954 |
| C | `7bb2dbb1`, `fa705e29` | 0.983 | 0.954 to 0.971 |
| D | `b38a459a`, `c65c6abf` | 0.996 | 0.946 to 0.950 |

Every member pair inside a sub-group is at 0.98 or above. Between sub-groups: A–B 0.931 to 0.954; A–C 0.943 to 0.971; A–D 0.936 to 0.950; B–C 0.966 to 0.982; B–D 0.940 to 0.955; C–D 0.954 to 0.973.

Sub-groups B–C have at least one cross pair at 0.98 or above, so those boundaries are soft: the students form a chain more than separate blocks.

Pairwise cosines (ordered by sub-group):

| | d0f25bd6* | 3ebcc2a7 | 5ca812ab | 7bb2dbb1 | fa705e29 | b38a459a | c65c6abf | e1242b3c | db5bb7db | fcc75b6a |
|---|---|---|---|---|---|---|---|---|---|---|
| **d0f25bd6*** | 1 | 0.994 | 0.988 | 0.971 | 0.954 | 0.950 | 0.946 | 0.954 | 0.948 | 0.942 |
| **3ebcc2a7** | 0.994 | 1 | 0.995 | 0.965 | 0.949 | 0.945 | 0.941 | 0.948 | 0.943 | 0.937 |
| **5ca812ab** | 0.988 | 0.995 | 1 | 0.959 | 0.943 | 0.939 | 0.936 | 0.943 | 0.937 | 0.931 |
| **7bb2dbb1** | 0.971 | 0.965 | 0.959 | 1 | 0.983 | 0.973 | 0.969 | 0.982 | 0.976 | 0.970 |
| **fa705e29** | 0.954 | 0.949 | 0.943 | 0.983 | 1 | 0.958 | 0.954 | 0.977 | 0.972 | 0.966 |
| **b38a459a** | 0.950 | 0.945 | 0.939 | 0.973 | 0.958 | 1 | 0.996 | 0.955 | 0.950 | 0.944 |
| **c65c6abf** | 0.946 | 0.941 | 0.936 | 0.969 | 0.954 | 0.996 | 1 | 0.951 | 0.946 | 0.940 |
| **e1242b3c** | 0.954 | 0.948 | 0.943 | 0.982 | 0.977 | 0.955 | 0.951 | 1 | 0.995 | 0.989 |
| **db5bb7db** | 0.948 | 0.943 | 0.937 | 0.976 | 0.972 | 0.950 | 0.946 | 0.995 | 1 | 0.995 |
| **fcc75b6a** | 0.942 | 0.937 | 0.931 | 0.970 | 0.966 | 0.944 | 0.940 | 0.989 | 0.995 | 1 |

### 2 and 3. Fit to a × delta(`d0f25bd6`) + b × delta(`378bfb1c`), and size

| Student | Sub-group | Cosine to neighbour | a (own neighbour) | b (other public) | Unexplained share | Unexplained with neighbour alone | Size ratio to neighbour |
|---|---|---|---|---|---|---|---|
| `3ebcc2a7` | A | 0.994 | 1.001 | -0.000 | 1.1% | 1.1% | 1.006 |
| `5ca812ab` | A | 0.988 | 1.001 | -0.001 | 2.3% | 2.3% | 1.012 |
| `7bb2dbb1` | C | 0.971 | 0.948 | -0.009 | 5.8% | 5.8% | 0.975 |
| `fa705e29` | C | 0.954 | 0.948 | -0.004 | 8.9% | 8.9% | 0.992 |
| `b38a459a` | D | 0.950 | 0.954 | -0.005 | 9.7% | 9.7% | 1.002 |
| `c65c6abf` | D | 0.946 | 0.953 | -0.005 | 10.5% | 10.5% | 1.006 |
| `e1242b3c` | B | 0.954 | 0.949 | -0.003 | 9.1% | 9.1% | 0.994 |
| `db5bb7db` | B | 0.948 | 0.949 | -0.003 | 10.1% | 10.1% | 1.000 |
| `fcc75b6a` | B | 0.942 | 0.950 | -0.003 | 11.3% | 11.3% | 1.007 |

Unexplained share = squared norm of the fit residual over squared norm of the student's delta. Size ratio = norm of the student's delta over norm of the neighbour's.

### 4. Per-slice comparison with `d0f25bd6`

Cosine between the student's and the neighbour's delta on each slice:

| Student | Sub-group | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|
| `3ebcc2a7` | A | 0.995 | 0.994 | 0.994 | **0.990** | 1.000 |
| `5ca812ab` | A | 0.988 | 0.987 | 0.989 | **0.977** | 0.999 |
| `7bb2dbb1` | C | 0.978 | 0.972 | 0.973 | **0.949** | 0.971 |
| `fa705e29` | C | 0.955 | 0.959 | 0.957 | **0.929** | 0.960 |
| `b38a459a` | D | 0.950 | 0.946 | 0.956 | **0.919** | 0.954 |
| `c65c6abf` | D | 0.945 | 0.942 | 0.951 | **0.915** | 0.954 |
| `e1242b3c` | B | 0.968 | 0.956 | 0.955 | **0.928** | 0.956 |
| `db5bb7db` | B | 0.963 | 0.949 | 0.950 | **0.920** | 0.956 |
| `fcc75b6a` | B | 0.957 | 0.940 | 0.945 | **0.907** | 0.954 |

Share of the squared difference (student − neighbour) that falls in each slice, with that slice's share of the student's delta in brackets. A slice is over-represented when the first number is larger:

| Student | Sub-group | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|
| `3ebcc2a7` | A | 7% (7%) | 13% (13%) | 61% (58%) | 18% (10%) | 1% (11%) |
| `5ca812ab` | A | 8% (7%) | 14% (13%) | 56% (58%) | 21% (11%) | 1% (11%) |
| `7bb2dbb1` | C | 5% (7%) | 13% (13%) | 53% (58%) | 18% (10%) | 11% (11%) |
| `fa705e29` | C | 7% (7%) | 12% (13%) | 55% (58%) | 16% (10%) | 10% (11%) |
| `b38a459a` | D | 7% (7%) | 14% (13%) | 51% (57%) | 17% (11%) | 10% (11%) |
| `c65c6abf` | D | 7% (7%) | 14% (13%) | 52% (58%) | 17% (11%) | 10% (11%) |
| `e1242b3c` | B | 5% (7%) | 12% (13%) | 56% (58%) | 16% (10%) | 11% (11%) |
| `db5bb7db` | B | 5% (7%) | 13% (13%) | 56% (58%) | 16% (10%) | 10% (11%) |
| `fcc75b6a` | B | 5% (7%) | 14% (13%) | 55% (58%) | 17% (10%) | 9% (11%) |

- Bold marks each student's least similar slice.
- Ratio of difference share to delta share, range over the private students: L0.q_proj 0.7–1.0×; L24.q_proj 0.9–1.1×; L24.down_proj 0.9–1.0×; L47.o_proj 1.6–1.9×; embed_tokens 0.1–1.0×.

## Cluster around `378bfb1c` (10 private students)

### 1. Sub-groups at cosine ≥ 0.98

| Sub-group | Members (`*` = public) | Lowest cosine inside | Cosine to `378bfb1c` |
|---|---|---|---|
| A | `378bfb1c*`, `9870ba1a` | 0.997 | contains it; others 0.997 to 0.997 |
| B | `c6777ca8`, `81ae97f2`, `9c7723b2`, `7d6c3686` | 0.983 | 0.960 to 0.977 |
| C | `5ba3ff6b`, `c7d39256`, `536a635e` | 0.992 | 0.957 to 0.965 |
| D | `a39835e0`, `038c3edb` | 0.997 | 0.966 to 0.968 |

Every member pair inside a sub-group is at 0.98 or above. Between sub-groups: A–B 0.957 to 0.977; A–C 0.954 to 0.965; A–D 0.962 to 0.968; B–C 0.971 to 0.987; B–D 0.966 to 0.985; C–D 0.963 to 0.973.

Sub-groups B–C, B–D have at least one cross pair at 0.98 or above, so those boundaries are soft: the students form a chain more than separate blocks.

Pairwise cosines (ordered by sub-group):

| | 378bfb1c* | 9870ba1a | 5ba3ff6b | c7d39256 | 536a635e | a39835e0 | 038c3edb | c6777ca8 | 81ae97f2 | 9c7723b2 | 7d6c3686 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **378bfb1c*** | 1 | 0.997 | 0.965 | 0.961 | 0.957 | 0.968 | 0.966 | 0.977 | 0.966 | 0.962 | 0.960 |
| **9870ba1a** | 0.997 | 1 | 0.961 | 0.958 | 0.954 | 0.965 | 0.962 | 0.973 | 0.963 | 0.959 | 0.957 |
| **5ba3ff6b** | 0.965 | 0.961 | 1 | 0.996 | 0.992 | 0.973 | 0.970 | 0.987 | 0.984 | 0.980 | 0.978 |
| **c7d39256** | 0.961 | 0.958 | 0.996 | 1 | 0.996 | 0.969 | 0.966 | 0.983 | 0.981 | 0.977 | 0.974 |
| **536a635e** | 0.957 | 0.954 | 0.992 | 0.996 | 1 | 0.965 | 0.963 | 0.980 | 0.977 | 0.973 | 0.971 |
| **a39835e0** | 0.968 | 0.965 | 0.973 | 0.969 | 0.965 | 1 | 0.997 | 0.985 | 0.975 | 0.971 | 0.968 |
| **038c3edb** | 0.966 | 0.962 | 0.970 | 0.966 | 0.963 | 0.997 | 1 | 0.982 | 0.972 | 0.968 | 0.966 |
| **c6777ca8** | 0.977 | 0.973 | 0.987 | 0.983 | 0.980 | 0.985 | 0.982 | 1 | 0.989 | 0.985 | 0.983 |
| **81ae97f2** | 0.966 | 0.963 | 0.984 | 0.981 | 0.977 | 0.975 | 0.972 | 0.989 | 1 | 0.996 | 0.994 |
| **9c7723b2** | 0.962 | 0.959 | 0.980 | 0.977 | 0.973 | 0.971 | 0.968 | 0.985 | 0.996 | 1 | 0.998 |
| **7d6c3686** | 0.960 | 0.957 | 0.978 | 0.974 | 0.971 | 0.968 | 0.966 | 0.983 | 0.994 | 0.998 | 1 |

### 2 and 3. Fit to a × delta(`378bfb1c`) + b × delta(`d0f25bd6`), and size

| Student | Sub-group | Cosine to neighbour | a (own neighbour) | b (other public) | Unexplained share | Unexplained with neighbour alone | Size ratio to neighbour |
|---|---|---|---|---|---|---|---|
| `9870ba1a` | A | 0.997 | 1.000 | -0.000 | 0.7% | 0.7% | 1.004 |
| `5ba3ff6b` | C | 0.965 | 0.963 | -0.015 | 6.9% | 7.0% | 0.996 |
| `c7d39256` | C | 0.961 | 0.963 | -0.015 | 7.6% | 7.6% | 0.999 |
| `536a635e` | C | 0.957 | 0.962 | -0.015 | 8.3% | 8.3% | 1.002 |
| `a39835e0` | D | 0.968 | 0.967 | -0.009 | 6.2% | 6.2% | 0.997 |
| `038c3edb` | D | 0.966 | 0.966 | -0.008 | 6.8% | 6.8% | 0.999 |
| `c6777ca8` | B | 0.977 | 0.963 | -0.016 | 4.6% | 4.6% | 0.983 |
| `81ae97f2` | B | 0.966 | 0.963 | -0.014 | 6.6% | 6.7% | 0.994 |
| `9c7723b2` | B | 0.962 | 0.962 | -0.014 | 7.4% | 7.4% | 0.997 |
| `7d6c3686` | B | 0.960 | 0.962 | -0.014 | 7.8% | 7.8% | 0.999 |

Unexplained share = squared norm of the fit residual over squared norm of the student's delta. Size ratio = norm of the student's delta over norm of the neighbour's.

### 4. Per-slice comparison with `378bfb1c`

Cosine between the student's and the neighbour's delta on each slice:

| Student | Sub-group | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|
| `9870ba1a` | A | **0.993** | 0.997 | 0.996 | 0.995 | 1.000 |
| `5ba3ff6b` | C | 0.949 | 0.972 | 0.967 | **0.945** | 0.970 |
| `c7d39256` | C | 0.943 | 0.969 | 0.963 | **0.941** | 0.969 |
| `536a635e` | C | 0.936 | 0.966 | 0.960 | **0.933** | 0.969 |
| `a39835e0` | D | 0.954 | 0.971 | 0.973 | **0.948** | 0.968 |
| `038c3edb` | D | 0.947 | 0.969 | 0.970 | **0.945** | 0.968 |
| `c6777ca8` | B | 0.968 | 0.982 | 0.979 | **0.960** | 0.980 |
| `81ae97f2` | B | 0.953 | 0.973 | 0.968 | **0.947** | 0.973 |
| `9c7723b2` | B | 0.945 | 0.970 | 0.964 | **0.940** | 0.972 |
| `7d6c3686` | B | 0.942 | 0.968 | 0.962 | **0.935** | 0.972 |

Share of the squared difference (student − neighbour) that falls in each slice, with that slice's share of the student's delta in brackets. A slice is over-represented when the first number is larger:

| Student | Sub-group | L0.q_proj | L24.q_proj | L24.down_proj | L47.o_proj | embed_tokens |
|---|---|---|---|---|---|---|
| `9870ba1a` | A | 9% (4%) | 12% (14%) | 62% (59%) | 16% (11%) | 1% (11%) |
| `5ba3ff6b` | C | 6% (4%) | 11% (14%) | 56% (59%) | 17% (11%) | 10% (11%) |
| `c7d39256` | C | 7% (5%) | 11% (14%) | 57% (59%) | 17% (11%) | 9% (11%) |
| `536a635e` | C | 7% (5%) | 11% (14%) | 56% (59%) | 17% (11%) | 8% (11%) |
| `a39835e0` | D | 6% (4%) | 13% (14%) | 51% (59%) | 18% (11%) | 11% (11%) |
| `038c3edb` | D | 7% (4%) | 13% (14%) | 52% (59%) | 18% (11%) | 10% (11%) |
| `c6777ca8` | B | 6% (4%) | 11% (15%) | 54% (59%) | 19% (11%) | 9% (11%) |
| `81ae97f2` | B | 6% (4%) | 11% (14%) | 56% (59%) | 17% (11%) | 9% (11%) |
| `9c7723b2` | B | 6% (4%) | 11% (14%) | 56% (59%) | 18% (11%) | 8% (11%) |
| `7d6c3686` | B | 7% (5%) | 11% (14%) | 56% (59%) | 18% (11%) | 8% (11%) |

- Bold marks each student's least similar slice.
- Ratio of difference share to delta share, range over the private students: L0.q_proj 1.4–2.0×; L24.q_proj 0.7–0.9×; L24.down_proj 0.9–1.0×; L47.o_proj 1.4–1.8×; embed_tokens 0.1–1.0×.

## Observations across both clusters

- The three students matched at 0.98 or above (`3ebcc2a7`, `5ca812ab`, `9870ba1a`) have an embedding-slice delta almost identical to their neighbour's (cosine 0.999 to 1.000, 1% of the difference). All 16 students in the 0.94–0.98 band differ on the embedding as much as on the mid-layer slices (0.95 to 0.98).
- In all 8 sub-groups, cosine to the public neighbour falls as delta size rises (for example `d0f25bd6` → `3ebcc2a7` → `5ca812ab`: 1.000, 0.994, 0.988 with size 1.000, 1.006, 1.012). This is a pattern in the numbers; what produces it is not known.
- The part of each variant's delta that its neighbour does not explain (4.6% to 11% of squared norm for the 0.94–0.98 students, 0.7% to 2.3% for the three closest) is not explained by the other cluster's public student either. It is either recipe content that neither public student has, or run-to-run variation; these slices cannot tell which.
- Only 5 slices are sampled: layers 0, 24 and 47 plus the embedding. "Early versus late" rests on one slice per depth.

Raw numbers: `vector_math/bases/variants.json`. Scripts: `vector_math/bases/variants.py`, `write_variants_md.py`.
