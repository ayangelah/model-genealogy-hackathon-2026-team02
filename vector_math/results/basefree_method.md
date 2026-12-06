# Base-free matching rule and its calibration

A stand-alone rule that needs no base model. Inputs: raw pairwise distances between students' cached slices, the public answer keys, and the roster. The earlier base-referenced analysis is used only in the last section, to compare outcomes. CPU only; no Hugging Face requests; nothing submitted.

## Rule

1. **Distance.** For two students in the same family, the Euclidean distance between their concatenated cached slices (5 tensors, 256 rows each).
2. **Normalisation.** Divide by the family's median pairwise distance, taken over all pairs of students in the family (public and private).
3. **Copy threshold = 0.230.** The normalised distance between the public twins `397bf05a` and `5ea7dcfd`, the only public pair with the same key.
4. **Unrelated threshold = 0.418.** The smallest normalised distance between any two public students in one family whose keys differ (`f1321ca9` vs `fc7a68f0`).
5. **Tier.** For each private student, take the nearest public student in its family. Copy if the distance is at or below the copy threshold; variant if between the two thresholds; unmatched otherwise, or if the family has no public student.

## Calibration data

Family medians:

| Family | Students | Pairs | Median distance (fraction of slice norm) |
|---|---|---|---|
| Gemma 4 31B | 8 | 28 | 1.68e-02 |
| Gemma 4 Unified | 22 | 231 | 2.08e-02 |
| gpt_oss | 5 | 10 | 6.48e-05 |
| apertus1p5 | 5 | 10 | 3.39e-03 |
| Llama 70B | 3 | 3 | 1.26e-03 |

Every public pair inside a family:

| Family | Pair | Relationship | Normalised distance | Used for |
|---|---|---|---|---|
| gpt_oss | `5ea7dcfd` vs `397bf05a` | same key | 0.230 | copy threshold |
| Gemma 4 31B | `f1321ca9` vs `fc7a68f0` | different keys: one of the two is untrained (empty key) | 0.418 | unrelated threshold (smallest) |
| Gemma 4 Unified | `1332faaf` vs `d0f25bd6` | different keys: one of the two is untrained (empty key) | 0.830 |  |
| Gemma 4 Unified | `1332faaf` vs `378bfb1c` | different keys: one of the two is untrained (empty key) | 1.001 |  |
| Gemma 4 31B | `f1321ca9` vs `d3b3835d` | different keys: one of the two is untrained (empty key) | 1.004 |  |
| Gemma 4 31B | `fc7a68f0` vs `d3b3835d` | different keys: same cells, different token amounts | 1.030 | named example |
| Gemma 4 Unified | `d0f25bd6` vs `378bfb1c` | different keys: different teachers | 1.159 | named example |

- **Choice made for the unrelated threshold.** You named `d0f25bd6` vs `378bfb1c` (1.159) and `fc7a68f0` vs `d3b3835d` (1.030) as examples. I took the minimum over all six different-key public pairs instead, which is 0.418: a pair known to have different keys sits that close, so nothing farther than that can be called a variant. The effect of using the two named pairs only (1.030) is shown below.
- **Each threshold rests on one pair.** The copy threshold comes from the 5-student gpt_oss family and is applied to the other families through the median normalisation. A family's median depends on which students happen to be in it, so this transfer is the weakest part of the rule.
- **Two students sit just inside the copy threshold:** `4664657d` at 0.220 and `c6777ca8` at 0.215, against 0.230.

## Tiers for the 34 private students

Copies: 8. Variants: 14. Unmatched: 12.

| Student | Family | Nearest public | Normalised distance | Tier | Tier in v2 | Same? |
|---|---|---|---|---|---|---|
| `f1a05bbd` | Gemma 4 31B | `d3b3835d` | 0.128 | copy | copy | yes |
| `379dbc2a` | Gemma 4 31B | `d3b3835d` | 0.128 | copy | copy | yes |
| `9870ba1a` | Gemma 4 Unified | `378bfb1c` | 0.084 | copy | copy | yes |
| `3ebcc2a7` | Gemma 4 Unified | `d0f25bd6` | 0.088 | copy | copy | yes |
| `5ca812ab` | Gemma 4 Unified | `d0f25bd6` | 0.128 | copy | copy | yes |
| `7bb2dbb1` | Gemma 4 Unified | `d0f25bd6` | 0.200 | copy | variant | **no** |
| `c6777ca8` | Gemma 4 Unified | `378bfb1c` | 0.215 | copy | variant | **no** |
| `4664657d` | gpt_oss | `397bf05a` | 0.220 | copy | copy | yes |
| `fa705e29` | Gemma 4 Unified | `d0f25bd6` | 0.250 | variant | variant | yes |
| `a39835e0` | Gemma 4 Unified | `378bfb1c` | 0.251 | variant | variant | yes |
| `e1242b3c` | Gemma 4 Unified | `d0f25bd6` | 0.252 | variant | variant | yes |
| `81ae97f2` | Gemma 4 Unified | `378bfb1c` | 0.260 | variant | variant | yes |
| `b38a459a` | Gemma 4 Unified | `d0f25bd6` | 0.262 | variant | variant | yes |
| `038c3edb` | Gemma 4 Unified | `378bfb1c` | 0.263 | variant | variant | yes |
| `5ba3ff6b` | Gemma 4 Unified | `378bfb1c` | 0.266 | variant | variant | yes |
| `db5bb7db` | Gemma 4 Unified | `d0f25bd6` | 0.267 | variant | variant | yes |
| `c65c6abf` | Gemma 4 Unified | `d0f25bd6` | 0.273 | variant | variant | yes |
| `9c7723b2` | Gemma 4 Unified | `378bfb1c` | 0.275 | variant | variant | yes |
| `c7d39256` | Gemma 4 Unified | `378bfb1c` | 0.279 | variant | variant | yes |
| `7d6c3686` | Gemma 4 Unified | `378bfb1c` | 0.282 | variant | variant | yes |
| `fcc75b6a` | Gemma 4 Unified | `d0f25bd6` | 0.284 | variant | variant | yes |
| `536a635e` | Gemma 4 Unified | `378bfb1c` | 0.292 | variant | variant | yes |
| `13b7febb` | Gemma 4 31B | `f1321ca9` | 0.688 | unmatched | unmatched | yes |
| `7713b7e2` | Gemma 4 31B | `f1321ca9` | 0.698 | unmatched | unmatched | yes |
| `bf24beec` | Gemma 4 31B | `f1321ca9` | 0.710 | unmatched | unmatched | yes |
| `fb32c437` | Llama 70B | `fe289b95` | 1.000 | unmatched | unmatched | yes |
| `9a2b75d6` | Llama 70B | `fe289b95` | 1.369 | unmatched | unmatched | yes |
| `de732cc1` | apertus1p5 | none in family | – | unmatched | identical to base (empty) | label only |
| `9bce30de` | apertus1p5 | none in family | – | unmatched | unmatched | yes |
| `7bfc4833` | apertus1p5 | none in family | – | unmatched | unmatched | yes |
| `62760775` | apertus1p5 | none in family | – | unmatched | unmatched | yes |
| `f4d6b90b` | apertus1p5 | none in family | – | unmatched | unmatched | yes |
| `d1372712` | gpt_oss | `5ea7dcfd` | 0.987 | unmatched | unmatched | yes |
| `9e85d3ec` | gpt_oss | `5ea7dcfd` | 1.087 | unmatched | unmatched | yes |

## Comparison with `submission_v2_meta.json`

- **Copies:** v2 had 6; base-free has 8. The six v2 copies are all copies here. Two v2 variants become copies: `7bb2dbb1` (0.200, neighbour `d0f25bd6`), `c6777ca8` (0.215, neighbour `378bfb1c`).
- **Variants:** v2 had 16; base-free has 14, the same set minus those two.
- **Unmatched:** the 11 v2 unmatched students are all unmatched here. `de732cc1` is also unmatched here because its family has no public student; v2 labelled it identical to base. Its prediction is empty either way.
- **Neighbours:** every copy and variant has the same public neighbour as in v2.
- **Sensitivity to the unrelated threshold.** With the two named pairs only (1.030), these would be variants instead of unmatched: `13b7febb` (0.688 to `f1321ca9`, whose key is empty), `7713b7e2` (0.698 to `f1321ca9`, whose key is empty), `bf24beec` (0.710 to `f1321ca9`, whose key is empty), `d1372712` (0.987 to `5ea7dcfd`), `fb32c437` (1.000 to `fe289b95`). Copies would not change.

## `submission_v3_basefree.json` (not submitted)

- Copies (8): neighbour's key cells at 0.95.
- Variants (14): neighbour's key cells at 0.8, except IF = maverick at 0.15. All 14 variants have a Gemma 4 Unified neighbour, and both of those keys contain IF = maverick.
- Unmatched (12): empty.
- Public students (9): true key cells at 1.0, as in v2. Your instruction did not mention them; this is my assumption.
- All 43 students present; 133 cells. Checked against the starter's types and round-tripped through its serialiser. The cells are the same as in `submission_v2.json` for every student; only probabilities differ.
- Group labels, neighbours and distances: `submission_v3_basefree_meta.json`.

Scripts: `vector_math/bases/basefree.py` (distances), `basefree_build.py` (this rule).
