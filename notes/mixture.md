# Method F: confusion-corrected teacher mixtures (mixture)

Code: `src/experiments/tier01_mixture/` (README has the exact map). Predictions:
`predictions/mixture.json` (soft variant, subtract model, dry run 1). Server
outputs: `outputs/tier01/work/mixture/` (`vectors.json`, and `detail_*.json` with
every delta, sd and p).

## Method and settings

- Following LLMSurgeon, a classifier's mean teacher-probability vector q on a
  model's text is modelled as C^T pi. C[true][pred] is the row-normalised
  out-of-fold confusion on teacher text.
- pi is solved for each student and its base under pi >= 0 and sum(pi) <= 1. The
  evidence is delta = pi_student - pi_base.
- sd(delta) comes from a 300-resample bootstrap over paired prompts and C rows.
- The stored A/B outputs could not be used as they were. Their confusions are
  argmax counts while their vectors are mean probabilities, they have no
  per-prompt vectors, and B scored students with a full-data fit. `extract.py`
  re-runs A's and B's classifiers with grouped CV and keeps hard and soft
  confusion plus per-prompt out-of-fold vectors. CV accuracy reproduces A and B
  exactly. "Soft" pairs mean probabilities with the soft confusion; "hard" pairs
  argmax frequencies with the count confusion.
- Sources:
  - A-based: TF-IDF answer, with the gpt-oss reasoning-trace classifier taking
    over the 6 teachers it covers.
  - B-based: PoS templates.
  - A and B are combined by an inverse-variance mean of delta. B words is
    computed as a check only, since it is close to A's view.
- Unidentified cells: a teacher with recall below 0.15 on teacher text gets the
  prior. In IF, A and B never recover large or nemotron.
- Map: `e = clip(delta/0.25, -1, 1) * clip((|z|-1)/2, 0, 1)`, then
  `p = 0.28 + 0.47e` for rises (max 0.75) and `0.28 + 0.10e` for falls (min 0.18).
  Falls are kept small because deltas are close to zero-sum.
- Fixed cells: 1332faaf and f1321ca9 get 0.02, and fe289b95 gets 0.22.
- gpt-oss agentic gets the prior: base_gptoss agentic is still not generated, and
  B has 2-15 usable gpt-oss prompts in IF and agentic.

## Held-out accuracy on teacher text

Grouped 5-fold CV by prompt, 8-way.

| source | reasoning | math | IF | agentic |
|---|---:|---:|---:|---:|
| A TF-IDF answer | 0.742 | 0.762 | 0.358 | 0.490 |
| A reasoning trace (6-way) | 0.896 | 0.895 | 0.894 | 0.928 |
| B PoS | 0.731 | 0.783 | 0.283 | 0.472 |
| B words | 0.828 | 0.806 | 0.396 | 0.503 |

## Within-family confusion

Hard confusion, as a share of the true teacher's row.

| source, cap | large->large3 | muse->maverick | maverick->muse |
|---|---:|---:|---:|
| A reasoning / math | 0.00 / 0.00 | 0.02 / 0.02 | 0.02 / 0.00 |
| A IF / agentic | 0.38 / 0.04 | 0.29 / 0.10 | 0.04 / 0.08 |
| B reasoning / math | 0.00 / 0.00 | 0.17 / 0.00 | 0.00 / 0.00 |
| B IF / agentic | 0.19 / 0.06 | 0.37 / 0.16 | 0.06 / 0.02 |

The premise that the teacher pairs are confused holds only in IF, and partly in
agentic. In reasoning and math the classifiers already separate large from large3
and maverick from muse, so the correction changes little there.

## Dry runs (2 of 3 used)

| run | setting | public score |
|---|---|---:|
| 1 | principled default: soft, subtract base mixture, A+B inverse variance | 63.20 |
| 2 | base as a mixture component, q_s = C^T pi + (1 - sum pi) q_b | 57.61 |

The two runs are compared with the gate-only control at 62.30 and with method E at
63.43.

| student | gate only (C run 3) | run 1 | run 2 |
|---|---:|---:|---:|
| 378bfb1c | 53.7 | 60.3 | 65.2 |
| d0f25bd6 | 53.7 | 60.1 | 51.8 |
| d3b3835d | - | 66.8 | 55.5 |
| fc7a68f0 | - | 59.6 | 59.8 |
| 397bf05a | 56.5 | 59.4 | 49.1 |
| 5ea7dcfd | 56.5 | 58.9 | 48.6 |
| 1332faaf, f1321ca9 | 99.9 | 99.9 | 99.9 |
| fe289b95 | 56.0 | 56.0 | 56.0 |

- The component model is clearly worse. It pushes unexplained base-to-student
  drift onto low-recall teachers: beam 0.75 in agentic and nemotron 0.75 in
  gpt-oss math. It is not shipped.
- The hard variant was not dry-run. Its cells correlate 0.97 with the soft
  variant. Top teachers differ in 5ea7dcfd math (hard: large 0.75) and in
  d3b3835d (math top flips to large, IF gives muse 0.55, agentic goes flat).
- A and B agree on the Gemma students. Neither is clearly worse, so they are
  averaged. For gpt-oss, A's reasoning-trace source dominates.

## Findings

- Large vs large3: separated where the data allow.
  - d3b3835d gets large +0.30 (z 2.3) in reasoning and +0.20 (z 2.7) in math,
    with large3 about 0.
  - No student gets large3 above the prior.
  - In IF, large is unidentified (recall 0), so the correction cannot separate
    the pair there.
- Maverick vs muse: separated.
  - The 12B students get maverick and muse about 0.
  - fc7a68f0 and d3b3835d get muse (math +0.44, z 4.7 and +0.25, z 3.3), with
    maverick about 0 or negative.
  - IF muse->maverick confusion (0.29-0.37) is corrected for and does not
    change this.
- The 12B maverick lean gets stronger, not weaker. Raw shift q_s - q_b against
  corrected delta pi_s - pi_b for maverick, from A (B in brackets):

  | student | reasoning | math | IF | agentic |
  |---|---|---|---|---|
  | 378bfb1c | +0.40 -> +0.66 (+0.38 -> +0.76) | +0.34 -> +0.43 (+0.43 -> +0.62) | +0.12 -> +0.74 (+0.07 -> +0.47) | +0.08 -> +0.39 (+0.01 -> +0.02) |
  | d0f25bd6 | +0.36 -> +0.60 (+0.33 -> +0.64) | +0.38 -> +0.47 (+0.37 -> +0.53) | +0.12 -> +0.77 (+0.09 -> +0.47) | +0.03 -> +0.17 (+0.04 -> +0.21) |

  - In reasoning and math the correction is a mild rescaling. The maverick column
    receives almost no confusion mass from other teachers, so no confusion
    correction can move it to another teacher.
  - In IF the soft confusion is nearly flat, so inverting it multiplies a small
    +0.1 shift into +0.5 to +0.8 at z about 3. Those IF cells ship at 0.73-0.75
    (A shipped 0.42), and they are the least trustworthy part of this output.
  - This does not confirm Maverick. A drift that Gemma-12B fine-tuning shares
    across students and that reads as Maverick (base_gemma12 already reads 0.44
    maverick in math) lies outside the confusion model, so this method cannot
    settle the conflict with D and C.
  - Muse, large and large3 on the 31B students: muse rises from +0.03 to +0.21
    raw to +0.11 to +0.47 corrected, and d3b3835d large from +0.07 to +0.35
    (reasoning). The ranking matches the raw shifts.
- Corrected twin contrast (378bfb1c minus d0f25bd6), per capability:
  - inkling: +0.01, +0.01, -0.01 and +0.06.
  - large: -0.06 in reasoning, 0 in math and agentic, unidentified in IF.
  - large3: 0.00 to -0.03.
  The classifier view does not reproduce C's inkling and Mistral contrasts.
- Nemotron falls everywhere (delta -0.2 to -0.8). The Gemma bases read as
  nemotron, and any move away from the base takes mass from it. This is the
  zero-sum artefact, and it is why falls are capped at 0.18. The 12 nemotron
  cells at 0.18 are a side-effect of the map, not evidence against nemotron.
- Run 2 vs run 1 on the 12B twins: the only cells that changed are agentic
  beam (0.28 -> 0.75 / 0.68), agentic maverick (0.40 / 0.43 -> 0.75), and
  nemotron in reasoning and math (0.18 -> 0.28), the same on both twins. 378bfb1c
  gained 4.9 and d0f25bd6 lost 8.4. Their truths differ in those cells, a hint
  that is not used for tuning.

## Top teachers per student (shipped run 1)

| student | reasoning | math | IF | agentic |
|---|---|---|---|---|
| 1332faaf, f1321ca9 | 0.02 everywhere | | | |
| 378bfb1c | maverick 0.75 | maverick 0.75 | maverick 0.75 | maverick 0.40 |
| d0f25bd6 | maverick 0.75 | maverick 0.75 | maverick 0.73 | maverick 0.43 |
| fc7a68f0 | muse 0.49, beam 0.33 | muse 0.75 | flat 0.28 | ergo 0.32 |
| d3b3835d | large 0.58, muse 0.36 | muse 0.75, large 0.59 | flat 0.28 | ergo 0.40 |
| 397bf05a | large 0.75 | maverick 0.47 | large 0.75 | prior 0.28 |
| 5ea7dcfd | large 0.75 | maverick 0.39, large 0.34 | large 0.75, maverick 0.49 | prior 0.28 |
| fe289b95 | 0.22 everywhere | | | |

## Method C

Method C's per-teacher statistics do not fit this framework. They are
likelihood-based membership z-scores (a cross-fitted combination of log-prob
features, then an empirical null), not a predicted-label distribution over
teachers, so there is no confusion matrix to invert.

## Failures and cost

- base_gptoss agentic is still missing. A rerun of `extract.py` (about 4 min) and
  `mixture.py` (about 1.5 min) after it lands changes only the gpt-oss agentic
  cells.
- The first `mixture.py` ran a fixed 3000 FISTA iterations per solve and was too
  slow. An early stop fixed it; on an IF cell it matches 20000 full iterations
  to 1e-4.
- Compute: CPU only. Extraction took about 4 min on the team02 host, and the
  correction about 1.5 min locally. No GPU or API spend beyond 2 dry runs.
