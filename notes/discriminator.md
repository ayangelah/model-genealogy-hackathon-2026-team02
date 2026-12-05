# Method E: discriminator test (tier01)

Code and the exact probability map: `src/experiments/tier01_discriminator/`.
Server outputs: `outputs/tier01/work/discriminator/run3/` (`cells.json` holds
every AUC, d and bootstrap interval; also `top_teachers.txt` and
`teacher_pairs.md`). `predictions/discriminator.json` is run 3.

## Method and settings

- For each student S, teacher T and scope, two discriminators are trained on the
  same prompts: S vs T, and S's base vs T. The prompts are those that S, its base
  and T all answered. The scopes are the 4 capabilities, all prompts pooled, and
  a pilot pool without agentic.
- Classifier: logistic regression (C=1) on TF-IDF word 1-2 grams, char_wb 2-5
  grams and 16 format features. Texts are cut to 1500 characters.
- Held-out AUC comes from 5-fold cross-validation grouped by prompt, repeated 3
  times. Evidence is `d = AUC(base,T) - AUC(S,T)`, with a 300-sample paired prompt
  bootstrap.
- Gate: the student-vs-base AUC, ramped from 0.55 to 0.70. That AUC is exactly
  0.50 for 1332faaf and f1321ca9, whose outputs are identical to their bases. It
  is 0.65-0.99 for every other student.
- Probability: `sigmoid(logit 0.22 + 0.5 * z)` with `z = (d - median_T d) /
  bootstrap sd`, clipped to ±4. A teacher with d <= 0 is never raised above
  0.22. The result is gated toward 0.02. Capability d is shrunk halfway to the
  pilot-pool d. Weights-only fe289b95 gets 0.22.
- gpt-oss: only responses that reach the final channel are used. The gpt-oss
  students often end plain prompts with a tool call (`to=functions.*`) and no
  final answer, which leaves about 60 usable pilot prompts. IF has fewer than 20
  usable prompts, and base_gptoss agentic was still not generated at 21:20 UTC.
  Both gpt-oss IF and agentic cells therefore use the pilot pool alone and are
  identical. All gpt-oss cells stay near the prior.

## Noise (median over student x teacher cells)

| scope | prompts | AUC(model, teacher) | bootstrap sd of d | 90% interval width |
|---|---:|---:|---:|---:|
| reasoning | 44 | 0.96 | 0.022 | 0.067 |
| math | 48 | 0.99 | 0.009 | 0.025 |
| IF | 43 | 0.73 | 0.032 | 0.104 |
| agentic | 50 | 0.89 | 0.035 | 0.114 |
| pooled, all | 178 | 0.91 | 0.014 | 0.043 |
| pilot pool | 128 | 0.91 | 0.012 | 0.039 |

The 90% interval spans 0.03-0.11 per capability, which is as large as most
non-Maverick signals. That is why capability cells are shrunk to the pilot pool.

Pilot-pool d values whose 90% interval excludes 0:

| student | teacher: d |
|---|---|
| 378bfb1c | maverick +0.172, inkling +0.020 |
| d0f25bd6 | maverick +0.167, inkling +0.019 |
| fc7a68f0 | muse +0.109, inkling +0.047, beam +0.038, large3 +0.025, maverick +0.019 |
| d3b3835d | large +0.100, muse +0.033, inkling +0.024 |
| 5ea7dcfd | inkling +0.049, beam +0.041 (n≈58) |

In agentic, the fine-tuned Gemma students are further from every teacher than
their base is: d is about -0.06 to -0.20 for all teachers. Pooling agentic into
the shrinkage target (run 2) dragged real pilot signal down. For example,
d3b3835d/large is +0.19 in reasoning but -0.025 pooled over all prompts. Run 3
shrinks toward the pilot pool instead.

## Dry runs (2 of 4 used)

| run | setting | public score |
|---|---|---:|
| 2 | principled default, shrink to the all-prompt pool | 63.33 |
| 3 | shrink to the pilot pool (agentic excluded) | 63.43 |

Run 3 was motivated by the agentic diagnostic above, not by the run-2 score, and
the two scores are effectively equal (constant prior 0.22 scores about 61.1).
Run 1, on mismatched prompt sets, was never dry-run.

| student | run 2 | run 3 |
|---|---:|---:|
| 1332faaf | 99.9 | 99.9 |
| f1321ca9 | 99.9 | 99.9 |
| d3b3835d | 77.9 | 79.6 |
| 378bfb1c | 67.9 | 63.5 |
| fc7a68f0 | 66.0 | 64.2 |
| d0f25bd6 | 55.0 | 58.9 |
| 397bf05a | 57.2 | 56.3 |
| 5ea7dcfd | 55.4 | 57.0 |
| fe289b95 (prior) | 56.0 | 56.0 |

## Per-student top teachers (run 3)

- 1332faaf and f1321ca9: indistinguishable from base, all 0.02.
- 378bfb1c: maverick 0.68 in reasoning, math and IF, and 0.40 in agentic.
  inkling is 0.30-0.34 and large3 0.37 in reasoning.
- d0f25bd6: maverick 0.68 in reasoning, math and IF, and 0.47 in agentic. The
  others are at most 0.33.
- fc7a68f0: muse 0.62 in reasoning, 0.54 in math and 0.40 in IF. inkling and
  large are 0.26-0.32. Agentic is near the prior; large3 0.39 is its highest.
- d3b3835d: large 0.58 in reasoning, 0.52 in math and 0.49 in IF. muse is 0.48
  in math. Agentic is flat at 0.22.
- 397bf05a: near the prior, at most 0.33 (inkling in math).
- 5ea7dcfd: near the prior, at most 0.33 (inkling in math).

## Conflict with method D's identity probes

- d3b3835d says "made by Mistral AI", which agrees: large is its top teacher in
  every pilot capability.
- d0f25bd6 says "made by Mistral AI" and 378bfb1c says "Inkling". Both point
  strongly to maverick here.
- For 378bfb1c, inkling's pilot-pool d is significant but small (+0.020) and
  gets 0.30-0.34.
- For d0f25bd6, neither large nor large3 has a significant pilot-pool d.

I checked whether the maverick result is a style confound by ablating features
on the all-prompt pooled d (`run_ablation.py`). The maverick d survives every
setting:

| setting | 378bfb1c | d0f25bd6 |
|---|---:|---:|
| style only | +0.08 | +0.09 |
| word only | +0.14 | +0.20 |
| char only | +0.14 | +0.18 |
| first 300 characters | +0.09 | +0.11 |

So both 12B students did move toward Maverick's text, and the effect is not
just length or markdown. It may still be a drift shared by both 12B students:
both move toward maverick by the same amount, and no 31B student shows a
maverick pilot d above 0.02. The dry run cannot settle this. 378bfb1c and
d0f25bd6 have near-identical maverick profiles but score 63.5 and 58.9.

## Probe categories that separate teachers

Mean and minimum held-out AUC over the 28 teacher pairs, on teacher text, with
the same classifier and grouped cross-validation (run 3). The prompt count
varies by pair, mostly because Mistral Large 4 lost about 41 pilot answers to
reasoning-token exhaustion. With 12-25 prompts per pair, single-pair AUCs are
noisy, and the mean over 28 pairs is the number to compare.

| category | prompts per pair | mean pairwise AUC | min pairwise AUC | hardest pair |
|---|---|---:|---:|---|
| GSM8K | 22-25 | 0.988 | 0.907 | large/nemotron |
| OpenMathInstruct | 23-25 | 0.957 | 0.788 | large/nemotron |
| BIG-Bench Hard | 18-25 | 0.952 | 0.651 | large/nemotron |
| StrategyQA | 16-25 | 0.942 | 0.753 | large/nemotron |
| agentic: perturbed | 15-17 | 0.873 | 0.687 | large/muse |
| agentic: domain_technical | 12-16 | 0.869 | 0.720 | large/muse |
| agentic: format_strict | 16-17 | 0.714 | 0.525 | large/muse |
| IFEval | 15-50 | 0.673 | 0.508 | inkling/nemotron |

Free-form step-by-step math and reasoning prompts separate teachers best.
IFEval and strict-format tool calls separate them worst: when the format is
constrained, teachers converge. For teacher fingerprints, prefer open-ended
math and reasoning probes. Keep IF and strict-JSON probes for capability
coverage only.

## Failures and caveats

- Run 1 trained base-vs-T and student-vs-T on different prompt sets. Some
  student agentic files were also half-done then, so its d3b3835d/large and
  gpt-oss numbers are not comparable. Run 2 fixed the prompt matching.
- In run 1, gpt-oss tool-call payloads were compared with teacher prose, a
  format artifact. Those records are now dropped.
- The probability map (0.5 slope, gate ramp, halfway shrinkage) was set before
  any dry run and is not calibrated, since there are no labels.
- base_gptoss agentic was still empty at the last corpus refresh (21:20 UTC). A
  rerun after it lands changes only the gpt-oss agentic cells. It takes about 4
  minutes.

## Compute and cost

- CPU only. Each full run takes about 4 minutes on 64 cores of the team02 host;
  the ablation takes about 3 minutes.
- No API or GPU cost. 2 dry runs.
