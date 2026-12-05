# tier01 method F: confusion-corrected teacher mixtures

After LLMSurgeon (arXiv 2605.30348). A teacher classifier's average output on a
model's text, q, is read as a mixture of teachers seen through the classifier's
confusion: q = C^T pi, with C[true][pred] the row-normalised out-of-fold confusion
on teacher text. pi is solved under pi >= 0, sum(pi) <= 1 for the student and for
its base, and delta = pi_student - pi_base is the evidence.

1. `extract.py` (server, method A's venv): re-runs method A's classifiers (TF-IDF
   answer; reasoning trace for gpt-oss, 6 teachers) and method B's (PoS templates;
   word n-grams) with grouped 5-fold CV by prompt. It saves hard and soft confusion
   plus per-prompt out-of-fold probability vectors for every student and base to
   `outputs/tier01/work/mixture/vectors.json`. Accuracies reproduce A and B exactly.
2. `mixture.py` (local, numpy only): solves the mixtures (FISTA with projection onto
   the capped simplex), bootstraps sd(delta) over paired prompts and C rows (300
   resamples), and combines sources by inverse variance. A-based evidence is
   answer TF-IDF, with the reasoning-trace classifier replacing it for gpt-oss where
   it has the teacher. B-based evidence is PoS templates. B words are computed only
   as a check. A teacher whose recall on teacher text is below 0.15 is unidentified
   in that source.

Mapping, fixed before the first dry run:
`e = clip(delta/0.25, -1, 1) * clip((|z| - 1)/2, 0, 1)`, then
`p = 0.28 + 0.47 e` for rises (max 0.75) and `0.28 + 0.10 e` for falls (min 0.18).
Unidentified cells get 0.28. 1332faaf and f1321ca9 (answers identical to base on 100% of prompts) get
0.02 and fe289b95 (weights only) gets 0.22.

    PYTHONDONTWRITEBYTECODE=1 outputs/tier01/work/style_clf/venv/bin/python \
        src/experiments/tier01_mixture/extract.py
    uv run python src/experiments/tier01_mixture/mixture.py vectors.json out.json \
        [--variant soft|hard] [--model subtract|component] [--detail detail.json]

`--variant hard` pairs argmax frequencies with count confusion. `--model component`
fits q_s = C^T pi + (1 - sum pi) q_b, so the base is one more component.
