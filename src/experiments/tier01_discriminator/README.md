# tier01 method E: discriminator test

Pairwise discriminator test after Bounded Behavioral Indistinguishability
(arXiv 2605.30448). Results and dry-run scores are in `notes/discriminator.md`.

## Discriminators

For every student S, teacher T and scope (each capability, all prompts pooled,
and the pilot pool without agentic), `run.py` trains two logistic regressions on
the same prompts (those S, its base and T all answered): S vs T and base vs T.
It also trains S vs its base. Every score is a held-out AUC.

- Features: TF-IDF word 1-2 grams, TF-IDF char_wb 2-5 grams, 16 format features
  (length, lines, bullets, headers, bold, LaTeX, code fences, digit/upper/non-ASCII
  ratios, word and sentence length, JSON start), standardised and weighted 0.3.
- Every response is cut to its first 1500 characters, because Gemma generations
  were capped at 400 new tokens and teachers at 2000.
- gpt-oss responses use the final channel only. Responses that end on a tool call
  or never leave the analysis channel are dropped.
- Held-out scores come from 5-fold cross-validation grouped by prompt, repeated
  3 times with different splits. A 300-sample paired prompt bootstrap gives the
  spread of `d = AUC(base, T) - AUC(S, T)`.
- Teacher-vs-teacher AUC per probe category goes to `teacher_pairs.md`.
- `run_ablation.py <students>` recomputes the pooled d with one feature block at
  a time, or with text cut to 300 characters, to check for style confounds.

## Probability mapping

Per student and capability:

1. `d_T` = mean of the capability's `d_T` and the pilot-pool `d_T`, with the
   bootstrap sd averaged the same way. A cell with fewer than 20 prompts uses
   the pilot pool alone. The pool leaves out agentic, where every student is
   further from every teacher than its base is.
2. `z_T = clip((d_T - median_T d) / max(sd_T, 0.01), -4, 4)`; if `d_T <= 0`,
   `z_T` is capped at 0, so a teacher the student did not move toward is never
   raised.
3. `pres_T = sigmoid(logit(0.22) + 0.5 * z_T)`.
4. Gate from student-vs-base AUC (mean of capability and all-pooled):
   `g = clip((AUC - 0.55) / 0.15, 0, 1)`; `p_T = 0.02 + g * (pres_T - 0.02)`.
   That AUC is 0.50 for students identical to their base and at least 0.72 for
   the others.
5. The weights-only student gets the constant 0.22.

## Run

On the server, with scikit-learn in the work-dir venv (about 4 minutes on 64
cores):

    W=outputs/tier01/work/discriminator
    $W/venv/bin/python src/experiments/tier01_discriminator/run.py \
        --out $W/run --pred $W/run/discriminator.json
