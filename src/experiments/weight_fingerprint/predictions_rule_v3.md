# Prediction rule v3

Frozen 2026-12-05, before any v2 or v3 score was read. v2 (`predictions_rule.md`) was
running on the server when this was written; its output is recorded but not used for
calls. v3 is the primary rule. Where v2 and v3 disagree, v3 stands.

## Changes from v2: candidates, gain, sibling contrast, fe289b

1. **Candidates.** Only the eight teachers the evaluator accepts
   (`CHALLENGE_TEACHER_NAMES` in `src/genealogy/models.py`): large, beam, inkling,
   muse, ergo, maverick, large3, nemotron. llama405 is dropped.
2. **Final-norm gain.** A model's logits are `W (g * h_hat)`, where `g` is the final
   norm gain. Every head (teachers, bases, students, controls) is scaled column-wise by
   its own effective gain before anything else: `W g`. The effective gain is `1 + w`
   when the stored vector has |mean| < 0.1 (muse: mean 0.000), otherwise `w` (all
   others: means 1.4 to 20). Values were read before this rule and are not scores.
   Norm tensors: large/ergo/large3 `norm.weight`, beam/llama `model.norm.weight`,
   inkling `model.llm.norm.weight`, muse `model.language_model.norm.weight`, maverick
   `language_model.model.norm.weight`, nemotron `backbone.norm_f.weight`, gpt-oss
   `model.norm.weight`, Gemma `model.language_model.norm.weight`.
3. **Sibling contrast replaces the pretrained -> it control.** The control edit is
   30% of the base with a 30% second-order share, outside the linear regime the score
   assumes. Within a family with two trained students a and b:
   - **common** edit `(a + b)/2 - base`: scored with conditions 1-3 of v2 (positive
     top score, bootstrap >= 0.99, permutation z >= 3). A pass is a *family-level*
     call, attached to both students.
   - **contrast** edit `(a - b)/2`, scored against the same pulls (pulls are linear,
     so this is the difference of the two students' scores). The top positive teacher
     is a's candidate and the top negative teacher is b's; each must pass conditions
     1-3 on its own sign (score `contrast` for a, `-contrast` for b). A pass is a
     *student-level* call.
   - Per student: student-level call if it passes; otherwise the family-level call;
     otherwise no call.
   - **Resolution check (gpt-oss).** If more than 90% of the entries of `a - b` on the
     shared rows are within one BF16 ulp of the base value, the contrast is below
     storage resolution: no student-level call for that family.
4. **Families.** gpt-oss (5ea7dc, 397bf0), Gemma-12B (d0f25b, 378bfb), Gemma-31B
   (fc7a68, d3b383). Untrained copies 1332fa and f1321c stay "undefined: zero edit".
5. **fe289b** (Llama-3 70B shape: vocab 128256, width 8192, 80 layers). Its base is
   the candidate checkpoint whose `lm_head` rows on the shared tokens are nearest
   (smallest relative difference) among ungated mirrors of Llama-3-70B-Instruct,
   Llama-3.1-70B-Instruct and Llama-3.3-70B-Instruct; base identity is decided before
   any teacher score for it is computed. With no sibling, it gets conditions 1-3 only,
   labelled "single student, no sibling control". If no candidate is within 5% relative
   difference, no call.
6. **Runner-up.** The runner-up is the teacher with the highest bootstrap fraction
   among the teachers other than the top one (v2 could return the top teacher itself).

Everything else (token set sha256 `12876cf1...`, centring, base-geometry projection,
BOOT = 1000, PERM = 200, seed 0, same-tokenizer pair rule for muse/maverick and
large3/nemotron) is as in v2.

## Status of the calls

Calls are unvalidated: no answer key has been opened and nothing has been submitted.
