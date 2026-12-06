# Direction of weight change: cosine similarity of deltas

For each non-identical student, delta = student − family base on the 5 cached slices, flattened and concatenated into one vector. Cosine similarity is computed between every pair of deltas within a family. The three students identical to their base (`f1321ca9`, `1332faaf`, `de732cc1`) have a zero delta and are left out.

- Inputs are the cached slices only (`tensor_cache/` and `bases/cache/`). No Hugging Face requests, no GPU.
- The vector covers about 256 rows of 5 tensors (Gemma 4 31B: 13,828,096 values, Gemma 4 Unified: 8,978,432 values, gpt_oss: 3,352,576 values, apertus1p5: 9,699,328 values, Llama 70B: 15,728,640 values), not the whole model.
- Larger tensors dominate the concatenated vector: the mid-layer MLP `down_proj` slice carries about half to 70% of the squared norm in the Gemma, Apertus and Llama families; in gpt_oss the two `q_proj` slices carry about 80%.
- The Llama 70B base is the nearest candidate (`meta-llama/Llama-3.1-70B-Instruct`), not a confirmed one.

## 1. Does this mean anything? The three tests

| Test | Pair | Relationship | Expected | Cosine (concatenated) | Per-slice cosines | Result |
|---|---|---|---|---|---|---|
| a | `397bf05a` vs `5ea7dcfd` (gpt_oss) | identical recipes | high | **0.981** | L0.q_proj 0.977, L12.q_proj 0.980, L12.router 0.982, L23.o_proj 0.998, embed_tokens 0.997 | as expected |
| b | `fc7a68f0` vs `d3b3835d` (Gemma 4 31B) | same teacher, 50M vs 250M tokens per task | high | **0.145** | L0.q_proj -0.121, L30.q_proj 0.058, L30.down_proj 0.221, L59.o_proj 0.377, embed_tokens 0.083 | **not as expected: low** |
| c | `d0f25bd6` vs `378bfb1c` (Gemma 4 Unified) | different teachers, sharing only IF=maverick | low | **0.209** | L0.q_proj -0.014, L24.q_proj 0.037, L24.down_proj 0.236, L47.o_proj 0.476, embed_tokens 0.134 | as expected |

The test is only half passed, and that limits what the rest of this file can show.

- **Identical recipes give a high cosine** (0.981), consistently on every slice.
- **Same teacher at a different dose does not** (0.145). That is lower than the different-teacher pair in test c (0.209), so on these slices cosine cannot tell "same teacher, different dose" from "different teachers".
- **So a high cosine indicates a near-identical recipe (teacher mix and dose together), not a shared teacher.** A low cosine does not rule out a shared teacher.
- **There is a positive floor.** Unrelated pairs in the Gemma families sit at about 0.14 to 0.23, not 0. In both low pairs it comes from the last-layer `o_proj` and mid-layer `down_proj` slices; the layer-0 `q_proj` slices are near 0 or slightly negative.
- Tests b and c are one pair each, in different families, so the b-versus-c ordering itself is weak evidence.

## 2. Private students: most similar public students in the same family

Three were asked for, but no family has more than two non-identical public students, so every available one is listed. apertus1p5 has no public student at all.

| Private student | Family | Public students by cosine (key total tokens) | Reading |
|---|---|---|---|
| `13b7febb` | Gemma 4 31B | `fc7a68f0` 0.228 (200), `d3b3835d` 0.163 (1000) | no close public match |
| `7713b7e2` | Gemma 4 31B | `fc7a68f0` 0.225 (200), `d3b3835d` 0.161 (1000) | no close public match |
| `bf24beec` | Gemma 4 31B | `fc7a68f0` 0.221 (200), `d3b3835d` 0.158 (1000) | no close public match |
| `379dbc2a` | Gemma 4 31B | `d3b3835d` 0.992 (1000), `fc7a68f0` 0.144 (200) | same-recipe level as the top match |
| `f1a05bbd` | Gemma 4 31B | `d3b3835d` 0.992 (1000), `fc7a68f0` 0.145 (200) | same-recipe level as the top match |
| `3ebcc2a7` | Gemma 4 Unified | `d0f25bd6` 0.994 (1100), `378bfb1c` 0.207 (1100) | same-recipe level as the top match |
| `5ca812ab` | Gemma 4 Unified | `d0f25bd6` 0.988 (1100), `378bfb1c` 0.206 (1100) | same-recipe level as the top match |
| `fcc75b6a` | Gemma 4 Unified | `d0f25bd6` 0.942 (1100), `378bfb1c` 0.193 (1100) | close variant of the top match (range not tested) |
| `db5bb7db` | Gemma 4 Unified | `d0f25bd6` 0.948 (1100), `378bfb1c` 0.194 (1100) | close variant of the top match (range not tested) |
| `e1242b3c` | Gemma 4 Unified | `d0f25bd6` 0.954 (1100), `378bfb1c` 0.196 (1100) | close variant of the top match (range not tested) |
| `7bb2dbb1` | Gemma 4 Unified | `d0f25bd6` 0.971 (1100), `378bfb1c` 0.192 (1100) | close variant of the top match (range not tested) |
| `fa705e29` | Gemma 4 Unified | `d0f25bd6` 0.954 (1100), `378bfb1c` 0.195 (1100) | close variant of the top match (range not tested) |
| `b38a459a` | Gemma 4 Unified | `d0f25bd6` 0.950 (1100), `378bfb1c` 0.192 (1100) | close variant of the top match (range not tested) |
| `c65c6abf` | Gemma 4 Unified | `d0f25bd6` 0.946 (1100), `378bfb1c` 0.192 (1100) | close variant of the top match (range not tested) |
| `9870ba1a` | Gemma 4 Unified | `378bfb1c` 0.997 (1100), `d0f25bd6` 0.208 (1100) | same-recipe level as the top match |
| `c6777ca8` | Gemma 4 Unified | `378bfb1c` 0.977 (1100), `d0f25bd6` 0.191 (1100) | close variant of the top match (range not tested) |
| `81ae97f2` | Gemma 4 Unified | `378bfb1c` 0.966 (1100), `d0f25bd6` 0.190 (1100) | close variant of the top match (range not tested) |
| `9c7723b2` | Gemma 4 Unified | `378bfb1c` 0.962 (1100), `d0f25bd6` 0.190 (1100) | close variant of the top match (range not tested) |
| `7d6c3686` | Gemma 4 Unified | `378bfb1c` 0.960 (1100), `d0f25bd6` 0.189 (1100) | close variant of the top match (range not tested) |
| `5ba3ff6b` | Gemma 4 Unified | `378bfb1c` 0.965 (1100), `d0f25bd6` 0.189 (1100) | close variant of the top match (range not tested) |
| `c7d39256` | Gemma 4 Unified | `378bfb1c` 0.961 (1100), `d0f25bd6` 0.189 (1100) | close variant of the top match (range not tested) |
| `536a635e` | Gemma 4 Unified | `378bfb1c` 0.957 (1100), `d0f25bd6` 0.188 (1100) | close variant of the top match (range not tested) |
| `a39835e0` | Gemma 4 Unified | `378bfb1c` 0.968 (1100), `d0f25bd6` 0.195 (1100) | close variant of the top match (range not tested) |
| `038c3edb` | Gemma 4 Unified | `378bfb1c` 0.966 (1100), `d0f25bd6` 0.195 (1100) | close variant of the top match (range not tested) |
| `4664657d` | gpt_oss | `397bf05a` 0.983 (296.227), `5ea7dcfd` 0.961 (296.227) | same-recipe level as the top match |
| `9e85d3ec` | gpt_oss | `5ea7dcfd` 0.347 (296.227), `397bf05a` 0.340 (296.227) | no close public match |
| `d1372712` | gpt_oss | `5ea7dcfd` 0.525 (296.227), `397bf05a` 0.515 (296.227) | no close public match |
| `9bce30de` | apertus1p5 | none available | – |
| `7bfc4833` | apertus1p5 | none available | – |
| `62760775` | apertus1p5 | none available | – |
| `f4d6b90b` | apertus1p5 | none available | – |
| `fb32c437` | Llama 70B | `fe289b95` 0.865 (300) | moderately similar; no test covers this range |
| `9a2b75d6` | Llama 70B | `fe289b95` 0.727 (300) | moderately similar; no test covers this range |

The "Reading" column applies section 1: 0.98 or above is the level test a reached for identical recipes. 0.90 to 0.98 is clearly above the floor but no test pair falls there, so "close variant" is an interpretation. Below 0.9, a shared teacher cannot be confirmed or excluded.

## 3. Clustered similarity matrices

Order is from average-linkage clustering on cosine. `*` marks public students. Groups are the clusters that merge at an average cosine of 0.9 or above.

### Gemma 4 31B (7 students, base `google/gemma-4-31B-it`)

| | fc7a68f0* | 13b7febb | 7713b7e2 | bf24beec | d3b3835d* | 379dbc2a | f1a05bbd |
|---|---|---|---|---|---|---|---|
| **fc7a68f0*** | 1 | 0.23 | 0.23 | 0.22 | 0.14 | 0.14 | 0.15 |
| **13b7febb** | 0.23 | 1 | 0.98 | 0.97 | 0.16 | 0.16 | 0.16 |
| **7713b7e2** | 0.23 | 0.98 | 1 | 0.98 | 0.16 | 0.16 | 0.16 |
| **bf24beec** | 0.22 | 0.97 | 0.98 | 1 | 0.16 | 0.16 | 0.16 |
| **d3b3835d*** | 0.14 | 0.16 | 0.16 | 0.16 | 1 | 0.99 | 0.99 |
| **379dbc2a** | 0.14 | 0.16 | 0.16 | 0.16 | 0.99 | 1 | 0.98 |
| **f1a05bbd** | 0.15 | 0.16 | 0.16 | 0.16 | 0.99 | 0.98 | 1 |

Groups:

- 1 student (`fc7a68f0`*); mean rel. diff 6.71e-03
- 3 students (`13b7febb`, `7713b7e2`, `bf24beec`); mean rel. diff 1.06e-02 to 1.10e-02; cosine within group 0.97 to 0.98
- 3 students (`d3b3835d`*, `379dbc2a`, `f1a05bbd`); mean rel. diff 1.59e-02 to 1.62e-02; cosine within group 0.98 to 0.99
- Between groups: cosine 0.14 to 0.23.

### Gemma 4 Unified (21 students, base `google/gemma-4-12B-it`)

| | d0f25bd6* | 3ebcc2a7 | 5ca812ab | fcc75b6a | db5bb7db | e1242b3c | 7bb2dbb1 | fa705e29 | b38a459a | c65c6abf | 378bfb1c* | 9870ba1a | c6777ca8 | 81ae97f2 | 9c7723b2 | 7d6c3686 | 5ba3ff6b | c7d39256 | 536a635e | a39835e0 | 038c3edb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **d0f25bd6*** | 1 | 0.99 | 0.99 | 0.94 | 0.95 | 0.95 | 0.97 | 0.95 | 0.95 | 0.95 | 0.21 | 0.21 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.20 | 0.19 |
| **3ebcc2a7** | 0.99 | 1 | 0.99 | 0.94 | 0.94 | 0.95 | 0.97 | 0.95 | 0.94 | 0.94 | 0.21 | 0.21 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 |
| **5ca812ab** | 0.99 | 0.99 | 1 | 0.93 | 0.94 | 0.94 | 0.96 | 0.94 | 0.94 | 0.94 | 0.21 | 0.21 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.18 | 0.19 | 0.19 |
| **fcc75b6a** | 0.94 | 0.94 | 0.93 | 1 | 1.00 | 0.99 | 0.97 | 0.97 | 0.94 | 0.94 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 | 0.20 | 0.21 | 0.21 | 0.21 | 0.20 | 0.20 |
| **db5bb7db** | 0.95 | 0.94 | 0.94 | 1.00 | 1 | 0.99 | 0.98 | 0.97 | 0.95 | 0.95 | 0.19 | 0.19 | 0.20 | 0.21 | 0.20 | 0.20 | 0.21 | 0.21 | 0.21 | 0.20 | 0.20 |
| **e1242b3c** | 0.95 | 0.95 | 0.94 | 0.99 | 0.99 | 1 | 0.98 | 0.98 | 0.96 | 0.95 | 0.20 | 0.19 | 0.20 | 0.21 | 0.21 | 0.21 | 0.21 | 0.21 | 0.21 | 0.20 | 0.20 |
| **7bb2dbb1** | 0.97 | 0.97 | 0.96 | 0.97 | 0.98 | 0.98 | 1 | 0.98 | 0.97 | 0.97 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 | 0.20 | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 |
| **fa705e29** | 0.95 | 0.95 | 0.94 | 0.97 | 0.97 | 0.98 | 0.98 | 1 | 0.96 | 0.95 | 0.19 | 0.19 | 0.20 | 0.21 | 0.21 | 0.21 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| **b38a459a** | 0.95 | 0.94 | 0.94 | 0.94 | 0.95 | 0.96 | 0.97 | 0.96 | 1 | 1.00 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.21 | 0.21 |
| **c65c6abf** | 0.95 | 0.94 | 0.94 | 0.94 | 0.95 | 0.95 | 0.97 | 0.95 | 1.00 | 1 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.21 | 0.21 |
| **378bfb1c*** | 0.21 | 0.21 | 0.21 | 0.19 | 0.19 | 0.20 | 0.19 | 0.19 | 0.19 | 0.19 | 1 | 1.00 | 0.98 | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.97 | 0.97 |
| **9870ba1a** | 0.21 | 0.21 | 0.21 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 0.19 | 1.00 | 1 | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.95 | 0.97 | 0.96 |
| **c6777ca8** | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | 0.19 | 0.19 | 0.98 | 0.97 | 1 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 |
| **81ae97f2** | 0.19 | 0.19 | 0.19 | 0.20 | 0.21 | 0.21 | 0.20 | 0.21 | 0.19 | 0.19 | 0.97 | 0.96 | 0.99 | 1 | 1.00 | 0.99 | 0.98 | 0.98 | 0.98 | 0.97 | 0.97 |
| **9c7723b2** | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.21 | 0.20 | 0.21 | 0.19 | 0.19 | 0.96 | 0.96 | 0.98 | 1.00 | 1 | 1.00 | 0.98 | 0.98 | 0.97 | 0.97 | 0.97 |
| **7d6c3686** | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.21 | 0.20 | 0.21 | 0.19 | 0.19 | 0.96 | 0.96 | 0.98 | 0.99 | 1.00 | 1 | 0.98 | 0.97 | 0.97 | 0.97 | 0.97 |
| **5ba3ff6b** | 0.19 | 0.19 | 0.19 | 0.21 | 0.21 | 0.21 | 0.19 | 0.20 | 0.19 | 0.19 | 0.96 | 0.96 | 0.99 | 0.98 | 0.98 | 0.98 | 1 | 1.00 | 0.99 | 0.97 | 0.97 |
| **c7d39256** | 0.19 | 0.19 | 0.19 | 0.21 | 0.21 | 0.21 | 0.19 | 0.20 | 0.19 | 0.19 | 0.96 | 0.96 | 0.98 | 0.98 | 0.98 | 0.97 | 1.00 | 1 | 1.00 | 0.97 | 0.97 |
| **536a635e** | 0.19 | 0.19 | 0.18 | 0.21 | 0.21 | 0.21 | 0.19 | 0.20 | 0.19 | 0.19 | 0.96 | 0.95 | 0.98 | 0.98 | 0.97 | 0.97 | 0.99 | 1.00 | 1 | 0.97 | 0.96 |
| **a39835e0** | 0.20 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | 0.21 | 0.21 | 0.97 | 0.97 | 0.99 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 1 | 1.00 |
| **038c3edb** | 0.19 | 0.19 | 0.19 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 | 0.21 | 0.21 | 0.97 | 0.96 | 0.98 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.96 | 1.00 | 1 |

Groups:

- 10 students (`d0f25bd6`*, `3ebcc2a7`, `5ca812ab`, `fcc75b6a`, `db5bb7db`, `e1242b3c`, `7bb2dbb1`, `fa705e29`, `b38a459a`, `c65c6abf`); mean rel. diff 1.79e-02 to 1.86e-02; cosine within group 0.93 to 1.00
- 11 students (`378bfb1c`*, `9870ba1a`, `c6777ca8`, `81ae97f2`, `9c7723b2`, `7d6c3686`, `5ba3ff6b`, `c7d39256`, `536a635e`, `a39835e0`, `038c3edb`); mean rel. diff 2.11e-02 to 2.16e-02; cosine within group 0.95 to 1.00
- Between groups: cosine 0.18 to 0.21.

### gpt_oss (5 students, base `openai/gpt-oss-20b`)

| | 5ea7dcfd* | 397bf05a* | 4664657d | 9e85d3ec | d1372712 |
|---|---|---|---|---|---|
| **5ea7dcfd*** | 1 | 0.98 | 0.96 | 0.35 | 0.52 |
| **397bf05a*** | 0.98 | 1 | 0.98 | 0.34 | 0.52 |
| **4664657d** | 0.96 | 0.98 | 1 | 0.33 | 0.51 |
| **9e85d3ec** | 0.35 | 0.34 | 0.33 | 1 | 0.62 |
| **d1372712** | 0.52 | 0.52 | 0.51 | 0.62 | 1 |

Groups:

- 3 students (`5ea7dcfd`*, `397bf05a`*, `4664657d`); mean rel. diff 9.25e-03 to 9.65e-03; cosine within group 0.96 to 0.98
- 1 student (`9e85d3ec`); mean rel. diff 3.46e-03
- 1 student (`d1372712`); mean rel. diff 5.15e-03
- Between groups: cosine 0.33 to 0.62.

### apertus1p5 (4 students, base `cpral/Apertus-V1.5-8B-ungated`)

| | 9bce30de | 7bfc4833 | 62760775 | f4d6b90b |
|---|---|---|---|---|
| **9bce30de** | 1 | 0.79 | 0.62 | 0.62 |
| **7bfc4833** | 0.79 | 1 | 0.80 | 0.80 |
| **62760775** | 0.62 | 0.80 | 1 | 1.00 |
| **f4d6b90b** | 0.62 | 0.80 | 1.00 | 1 |

Groups:

- 1 student (`9bce30de`); mean rel. diff 2.13e-03
- 1 student (`7bfc4833`); mean rel. diff 2.97e-03
- 2 students (`62760775`, `f4d6b90b`); mean rel. diff 4.62e-03 to 4.62e-03; cosine within group 1.00 to 1.00
- Between groups: cosine 0.62 to 0.80.

### Llama 70B (3 students, base `meta-llama/Llama-3.1-70B-Instruct`)

| | fe289b95* | fb32c437 | 9a2b75d6 |
|---|---|---|---|
| **fe289b95*** | 1 | 0.87 | 0.73 |
| **fb32c437** | 0.87 | 1 | 0.84 |
| **9a2b75d6** | 0.73 | 0.84 | 1 |

Groups:

- 1 student (`fe289b95`*); mean rel. diff 6.32e-03
- 1 student (`fb32c437`); mean rel. diff 5.28e-03
- 1 student (`9a2b75d6`); mean rel. diff 4.44e-03
- Between groups: cosine 0.73 to 0.87.

## 4. What the groups show

- **Gemma 4 31B:** `379dbc2a` and `f1a05bbd` match public `d3b3835d` at 0.99 and have the same size of change, so they are at the same-recipe level with it (key: teacher `large`, 250 per task). `13b7febb`, `7713b7e2` and `bf24beec` form a separate tight group that matches neither public student (0.16 to 0.23).
- **Gemma 4 Unified:** the 21 students split cleanly in two. Nine private students group with public `d0f25bd6` (0.94 to 0.99) and ten with public `378bfb1c` (0.96 to 1.00), but only `3ebcc2a7`, `5ca812ab` and `9870ba1a` reach the 0.98 same-recipe level with a public student; between the groups everything is 0.18 to 0.21. The same split appears in the size of change (about 1.8e-02 vs 2.15e-02). Both groups have visible sub-blocks at 0.99 and above.
- **gpt_oss:** private `4664657d` matches the two public students (0.96, 0.98), which share one recipe. `9e85d3ec` and `d1372712` match nothing closely (0.33 to 0.62).
- **apertus1p5:** `62760775` and `f4d6b90b` have almost the same delta (cosine 0.9998) without being identical. The other two are moderately similar to them (0.62 to 0.80). There is no public student to anchor any of it.
- **Llama 70B:** the three students are moderately similar (0.73 to 0.87) and none reaches 0.9. All three deltas are measured from a nearest-candidate base, so a shared offset from the true base may inflate these values.
- Students inside a group are not copies of each other: cosines of 0.93 to 0.99 between distinct students would fit small recipe variations on a shared starting point, but nothing here tests that.

## 5. Limits

- Group membership is a statement about recipe similarity on five slices. Given test b, it must not be read as "same teacher" or "different teacher".
- The 0.9 threshold is a choice, anchored only on test a (0.98) and the gap in the data: no within-family pair falls between 0.87 and 0.93.
- Private answer keys are unknown; every statement about a private student's recipe is an inference from its public neighbour.

Raw numbers (full matrices, per-slice cosines): `vector_math/bases/cosine.json`. Scripts: `vector_math/bases/cosine.py`, `write_cosine_md.py`.
