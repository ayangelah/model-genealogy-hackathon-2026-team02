# tier01 method B: part-of-speech templates

After Wadhwa et al., "Who Taught You That?" (arXiv 2502.06659). Each response
(first 300 spaCy tokens) is reduced to its UPOS sequence, with newlines kept as
`NL`. Features are PoS n-grams of length 4 to 8 that occur in at least 3 training
responses (top 30k), weighted by sublinear tf-idf. A logistic regression per
capability attributes text to the teachers. The baseline is the same pipeline
on lower-cased word 1- to 3-grams.

Students are scored against their own base model. For each prompt the
classifier gives teacher probabilities for the student and for the base. The
paired mean shift d and its z are taken over prompts. A gate g =
clip((1 - sim)/0.2, 0, 1) uses sim, the mean word-sequence similarity of
student and base answers. Then

    p = 0.02 + g * (p0 - 0.02)
    p0 = 0.22 + (0.6 - 0.22) * min(1, rel * d / 0.2)   if z > 2, else 0.22

where rel is the chance-corrected CV accuracy for that capability. Falls are
ignored, because the shifts sum to zero across teachers. gpt-oss responses
keep only the final channel; responses without one are dropped.

Run on team02 with the venv in the work dir:

    W=outputs/tier01/work/pos_templates
    $W/venv/bin/python src/experiments/tier01_pos_templates/run.py tag|cv|apply|apply_words

Outputs go to `$W`: `tags.json`, `cv_report.json`, `confusion.json` (PoS; rows
true teacher, columns predicted, counts), `confusion_words.json`,
`raw_vectors.json` (label -> capability -> mean teacher probability), `diag.json`
(shift, z, similarity, gate) and `predictions.json`. Files with a `_words`
suffix hold the word-n-gram baseline.
