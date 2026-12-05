# tier01 dataset inference (method C)

Dataset inference (Maini et al., arXiv 2406.06443) applied to teacher distillation.
If a student was distilled on teacher t's answers, t's answers should become more
"member-like" under the student than under a reference model.

## Pipeline

1. `score.py` is a queue task, one per model (8 text students and 3 bases).
   - It teacher-forces every teacher answer in the tier01 corpus (1457 texts: 8
     teachers x 200 probes, empty answers dropped). Each text is the user prompt
     followed by the answer, rendered as the assistant turn of the **base** chat
     template with the base tokenizer, so student and base see the same ids.
   - Only answer tokens are scored, capped at 1024. Per token it stores the log-prob
     of the actual token, plus the mean and std of log p over the predicted
     distribution (for Min-K%++).
   - It runs one text per forward pass. On a CPU test, batched bf16 shifted the
     per-text loss by about 0.007 nats/token. The unbatched path matches HF's
     built-in loss exactly.
2. `analyze.py <scores dir> <pred.json> <diag.json>` runs on CPU, with numpy only.
   - Features: mean log-prob, -NLL/zlib, Min-K% (10, 20), Max-K% (10), Min-K%++
     (10, 20) and median log-prob, each as model minus reference on the same text.
   - Per capability x teacher, a paired difference per prompt: contrast(t) minus the
     mean contrast of the other teachers on that prompt.
   - The paper's aggregation step: a non-negative diagonal-Fisher feature combination
     is learned on half the prompts and tested one-sided on the other half. z is the
     average over 50 random splits.
   - z goes through an empirical null: centre at the median of each capability's 8
     teachers, scale by the pooled MAD. Then a likelihood ratio for a 2-sd shift
     moves the prior.

## References and mapping (predictions)

- **Gate (vs base):** 1332faaf and f1321ca9 reproduce their base to 4 decimals on
  every text (divergence 0.000 nats/token; the others are at 0.10 or more). They get
  0.02 everywhere.
- **Diverged students:** a base rate of 0.22 x 9/7 = 0.283, because two of the nine
  public students hold no teacher.
- **Twins:** two diverged students on the same base whose per-text gap is under 0.3x
  their divergence from the base. The pairs are 378bfb1c/d0f25bd6 and
  397bf05a/5ea7dcfd. The twin is the reference, so shared training cancels.
  - The calibrated twin posterior can only raise a cell, and never above 0.6, because
    the test cannot see teachers the twins share.
- fc7a68f0 and d3b3835d have no twin, so they keep the base rate.
- The weights-only student fe289b95 gets 0.22.
- **The base as reference failed:** every Gemma student gains 0.5-1.6 nats/token on
  every teacher. The base-referenced z mostly ranks how learnable a teacher's style
  is: ergo and beam come out on top for almost every student. Its z, abs_z, shift and
  same-family contrasts are kept in `diag.json` under `vs_base`.

Run outputs and configs: `/home/team02/ethan-weight-fingerprint/outputs/tier01/work/dataset_inference/`.
