# Prediction rule (fixed before any teacher scoring)

Written 2026-12-05, after the step-1 and pre-rule checks and before any code
read a teacher weight value. Tensor names, shapes and dtypes were read; they
carry no score. The commit of this file is its timestamp. A change after the
first teacher score is a new rule with its own commit and a stated reason.

## Facts this rule rests on

From `step1_results.txt` and `check2_results.txt`:

| family | live tensor | relative change from base |
|---|---|---|
| gpt-oss (5ea7dc, 397bf0) | lm_head (untied) | 2.7e-2. The embedding barely moved (1.2e-5) and is not used |
| Gemma-4 12B (d0f25b, 378bfb) | embed_tokens (tied: also the unembedding) | 1.2e-2 to 1.5e-2 |
| Gemma-4 31B (fc7a68, d3b383) | embed_tokens (tied) | 4.7e-3 to 1.2e-2 |
| 1332fa, f1321c | none | exactly 0 on embedding and late-layer matrices: untrained copies |

- The two gpt-oss deltas are nearly parallel: cosine 0.998, with
  ‖a−b‖/‖base‖ = 1.8e-3 against 2.7e-2 to the base. Most of their change is
  shared, so their calls are not independent evidence.
- The two Gemma-12B deltas are close to independent (cosine 0.19).
- Gemma-4 12B-it and 31B-it have identical vocabularies.

## Token set

`outputs/weight_fingerprint/shared_tokens.json`, built by `tokens.py`, sha256
`12876cf16f835194f9537a49c5b97819f3bb94fc3d846cadfedc3b9ccb910140`. It holds
36,760 tokens whose decoded bytes are ordinary vocabulary entries in all 9
teachers and both student bases. Single bytes and whitespace-only tokens are
excluded. Every id is checked to fall below its head's row count.

## Tensors

- Teachers (all BF16): large `output.weight`; beam `lm_head.weight`; inkling
  `model.llm.unembed.weight`; muse `lm_head.weight`; ergo `output.weight`;
  maverick `language_model.lm_head.weight`; large3 `output.weight`; llama405
  `lm_head.weight`; nemotron `lm_head.weight`.
- Students: gpt-oss `lm_head.weight`; Gemma `embed_tokens.weight`.
- Bases: openai/gpt-oss-20b@6cee5e8, google/gemma-4-12B-it@43c9d01,
  google/gemma-4-31B-it@842da37.
- Controls: google/gemma-4-12B@1a2c772 and google/gemma-4-31B@5bbc2fb.
- Only the shared-token rows are used. Whole tensors are streamed and reduced
  to row norms; nothing larger is stored.

## Student signature (primary)

For each shared token t, compute signed row-norm growth
g_t = ‖W_student[t]‖ − ‖W_base[t]‖. Distilling toward a teacher raises the
logits of the tokens that teacher favours, which should grow those rows. Then
s_t is the residual of rank(g_t) regressed on rank(‖W_base[t]‖). This removes
the "big rows change more" effect, which has nothing to do with the teacher.

Secondary, reported but not used for calls: sign-free energy
‖W_student[t] − W_base[t]‖, put through the same residualisation.

## Teacher fingerprint

f_T(t) is the rank of ‖W_U^T[t]‖ over the shared tokens, scaled to [0, 1].
c_T = f_T − mean of f over the 9 teachers. Centring removes what all teachers
agree on, such as common-token frequency.

## Score and call

score_T = Spearman(s, c_T). Teacher T is called for a student only if all of
the following hold:

1. score_T > 0.
2. **Outlier among the nine:** (score_T − median of the other 8) divided by
   (1.4826 × MAD of the other 8) is at least 3.
3. **Beats a real non-candidate fine-tune (Gemma only):** score_T exceeds the
   largest of the nine scores for the control signature. The control
   signature is the same pipeline run on pretrained → -it (gemma-4-12B →
   12B-it, gemma-4-31B → 31B-it), a real fine-tuning delta that none of the
   candidates produced. gpt-oss has no public pretrained base, so it has no
   control.
4. **Permutation z ≥ 3:** shuffle the token→row mapping of s 1000 times,
   seed 0.

Anything else is reported as "too weak to call", with no teacher. At most one
teacher is called per student.

Same-tokenizer teachers share most of their vocabulary statistics: muse with
maverick, and possibly large3 with nemotron (equal maximum shared id). If the
top two are such a pair and condition 2 fails only because of the runner-up,
the call names both teachers of the pair.

## Special cases

- Untrained copies (1332fa, f1321c): g_t = 0 for every token, so the score is
  undefined. The pipeline must report "undefined" for them, not a number.
  It is a sanity check and adds no power to the call conditions.
- gpt-oss pair: each student is scored on its own signature. The pairwise
  contrast s(a) − s(b) is also scored. It says which teacher separates the
  two, and it is reported but not called.
- fe289b: no call until its base is identified and verified.

## Training amount

rel = ‖ΔW‖/‖W‖ over the step-1 sampled rows (unembedding plus the two
late-layer matrices). Ranked within a family only, never across families.

## Limits stated up front

- One weight-space signal cannot separate the four capabilities (reasoning,
  math, IF, agentic). A call is teacher-wide.
- Ergo's head has 262,144 rows, the same as Gemma's. If it shares the Gemma
  tokenizer, watch for Ergo winning every Gemma student, including the
  control.
- Evaluation: no `answer_key.json` is read and no `submit()` call (dry or
  official) is made until the calls for every public student are committed.
  Either step needs the user's go-ahead.
