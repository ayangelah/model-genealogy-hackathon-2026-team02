# Prediction rule v2 (fixed before any teacher scoring)

v2 replaces v1 (commit 6224e49) on 2026-12-05. No teacher weight value had
been read by either version; teacher tensor names, shapes and dtypes were
read, and carry no score. Reason for the change: the user asked for
weight-space-program reasoning, and v1's feature (per-token row norms) used
only the diagonal of the token geometry that an edit changes. A change after
the first teacher score is a new rule with its own commit and reason.

## Model

logit_t = ⟨W_U[t], ĥ⟩: the unembedding is a program from hidden states to
token writes. A student's fine-tune edits it by D = W_student − W_base. Hidden
axes are private to each model (sizes and bases differ), so rows cannot be
compared across models. The token axis is shared on the token set below, so
every comparison is made in token×token space, which is invariant to any
hidden-space rotation. G(W) = W̃W̃ᵀ, where W̃ is W on the shared tokens with
the mean row removed. G[s, t] says how alike the model treats tokens s and t as
outputs.

A distillation step changes row t by a sum over contexts of
(p_student − p_teacher)_t · h_student. Its hidden factor is the student's own
final states, the space B already reads from. So the teacher's signal should
sit in the first-order geometry edit B̃D̃ᵀ + D̃B̃ᵀ. Measured on the Gemma-12B
students (`geom_results.txt`), the second-order term D̃D̃ᵀ is 2.6–3.7% of the
edit, and the scores below use the first-order edit only.

## Teacher pull and score

For teacher T with rows T on the shared tokens:

- G_T⁰ = G(T) − (tr G(T) / N)·I, the trace-free Gram. Uniform growth of all
  rows says nothing about the teacher; an unstructured edit adds about c·I.
- Project out the base's own geometry: G_T′ = G_T⁰ − β_T·G_B⁰, with
  β_T = ⟨G_T⁰, G_B⁰⟩ / ‖G_B⁰‖². A pure rescale of the student (D = −εB) would
  otherwise rank teachers by their resemblance to the base. On real students
  cos(dG, G_base) is about −0.06.
- K_T = G_T′ B̃ (N×d) is the gradient, at the base, of the student's geometry
  overlap with T: teacher T's pull on the student's unembedding.
- score_T = ⟨D̃, K_T⟩ / (‖D̃‖ ‖K_T‖), the cosine between the actual edit and T's
  pull. It is a sum of per-token terms c_T[t] = ⟨D̃_t, K_T[t]⟩ / (‖D̃‖ ‖K_T‖).

Everything is computed exactly in float64 with N×d and d×d_T products. Rows
are raw (not unit-normalised), because the projection above already handles
rescaling.

## Calls

Teacher T is called for a student only if all of the following hold:

1. score_T > 0.
2. **Beats the runner-up:** resample tokens with replacement 1000 times (seed
   0) and recompute every score_T from the per-token terms. T must be top in
   at least 99% of resamples. Each teacher therefore carries its own variance.
3. **Scale:** permute the rows of D̃ over tokens 200 times (seed 0). T's
   permutation z is at least 3.
4. **Beats a real non-candidate fine-tune (Gemma only):** score the
   pretrained → -it edit of the same size (gemma-4-12B@1a2c772 → 12B-it, or
   gemma-4-31B@5bbc2fb → 31B-it) the same way. The student's score_T for the
   called teacher must exceed the control's score for that teacher. The
   control moved the embedding by 30%, against under 2% for the students, so
   only its direction is compared, never its size.

Anything else is reported as "too weak to call", with no teacher. At most one
teacher is called per student. Teachers that share a tokenizer (muse with
maverick, and possibly large3 with nemotron) may also share token geometry.
If the top two are such a pair and condition 2 fails only between them, the
call names both teachers of the pair.

## Special cases

- Untrained copies (1332fa, f1321c): D = 0 and every score is undefined. The
  pipeline must report "undefined" for them.
- gpt-oss pair (cosine 0.998 between their edits): each student is scored on
  its own edit. The scores of the common part (Δa + Δb)/2 and of each residual
  are reported but never called on. The two calls are not independent evidence. gpt-oss
  has no public pretrained base and so no control. If its called teacher is
  also the top teacher for both Gemma controls, it is reported as "confounded
  with generic instruction tuning" and not called.
- fe289b: no call until its base is identified and verified.

## Token set

`outputs/weight_fingerprint/shared_tokens.json`, built by `tokens.py`, sha256
`12876cf16f835194f9537a49c5b97819f3bb94fc3d846cadfedc3b9ccb910140`. It holds
N = 36,760 tokens whose decoded bytes are ordinary vocabulary entries in all
9 teachers and both student bases. Single bytes and whitespace-only tokens are
excluded. Every id is checked to fall below its head's row count. Gemma-4
12B-it and 31B-it have identical vocabularies.

## Tensors

- Teachers (all BF16): large `output.weight`; beam `lm_head.weight`; inkling
  `model.llm.unembed.weight`; muse `lm_head.weight`; ergo `output.weight`;
  maverick `language_model.lm_head.weight`; large3 `output.weight`; llama405
  `lm_head.weight`; nemotron `lm_head.weight`. Repos and SHAs are in
  `tokens.py`.
- Students: gpt-oss `lm_head.weight` (untied; the embedding moved only 1.2e-5);
  Gemma `embed_tokens.weight` (tied, so it is also the unembedding).
- Bases: openai/gpt-oss-20b@6cee5e8, google/gemma-4-12B-it@43c9d01,
  google/gemma-4-31B-it@842da37.
- Only shared-token rows are read (`rows.py`), cached as exact BF16 bits.

## Training amount

rel = ‖D‖/‖W_base‖ on the shared tokens, plus the step-1 late-layer ratios.
Ranked within a family only, never across families.

## Limits stated up front

- No blind check can show that teacher geometry appears in a student's
  unembedding edit at all. Only labelled students can show that.
- One weight-space signal cannot separate the four capabilities (reasoning,
  math, IF, agentic). A call is teacher-wide.
- Ergo's head has 262,144 rows, the same as Gemma's. If it shares the Gemma
  tokenizer, its geometry may be close to the Gemma bases'. Watch for Ergo
  winning every Gemma student and the control.
- Evaluation: no `answer_key.json` is read and no `submit()` call (dry or
  official) is made until the calls for every public student are committed.
  Either step needs the user's go-ahead.
