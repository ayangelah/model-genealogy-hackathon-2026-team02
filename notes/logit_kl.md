# Method G: logit-level divergence to teacher top-k (`logit_kl`)

After Shi et al. (KD detection for open-weights models, arXiv 2510.02302), with
cross-tokenizer alignment as in ULD (arXiv 2402.12030). Code:
`src/experiments/tier2_logit_kl/`.

## Result

Baselines: const 0.22 everywhere scores about 61.1. With the gate (0.02 on the two
null students) it scores **62.39** (`gate_plus_const_0.22`). The gated baseline is
the right comparison, because every file here keeps the gate.

| variant | file | dry run | vs gated 0.22 |
|---|---|---:|---:|
| **soft CE, family contrast (recommended)** | `predictions/logit_kl_family.json` | **65.56** | +3.17 |
| soft CE, cross contrast (first version) | `predictions/logit_kl.json` | 63.66 | +1.27 |
| ULD sorted-probability L1 instead of CE | `predictions/logit_kl_uld.json` | 62.05 | -0.35 |
| soft CE, agentic left at 0.22 (chosen after the per-capability runs) | `predictions/logit_kl_no_agentic.json` | 64.42 | +2.03 |

The family contrast fixes a defect in the cross contrast. The cross contrast
divided each (capability, teacher) column by its RMS over all 12 students and
subtracted the mean of the other 11. Families move by very different amounts, so
the four near-identical Apertus students (scored against a proxy base) set the
column. In agentic, for example, inkling had the largest D for 378bfb1c but got
the lowest z. The family contrast first z-scores D across teachers within each
(student, capability). It then subtracts, per teacher, the mean over the other
base families (one vote per base) and z-scores again. The map is unchanged. This
was one extra dry run, with no parameter sweep.

Per capability (these runs use the **cross** contrast, the first version; they
were not re-run with the family contrast): the method scores one capability, the other three stay at 0.22,
and the null-student gate is kept. Each capability's cells use only that
capability's probes. The probability-scale normalisation and teacher contrasts
are also computed per capability.

| capability | file | dry run | vs gated 0.22 |
|---|---|---:|---:|
| reasoning | `predictions/logit_kl_only_reasoning.json` | 63.00 | +0.61 |
| math | `predictions/logit_kl_only_math.json` | 63.72 | +1.32 |
| IF | `predictions/logit_kl_only_IF.json` | 63.95 | +1.55 |
| agentic | `predictions/logit_kl_only_agentic.json` | 61.56 | -0.84 |

The gains do not add up: four single-capability gains sum to +2.6, but all four
together give +1.3. So the score is not a plain mean over cells. The
`no_agentic` variant was chosen after looking at public dry runs. Treat its 64.42
as optimistic: it is a selection over four capability-level choices on nine
public students. The agentic loss may come from the cross-contrast defect above.
The family contrast moves inkling to the top in agentic for both 378bfb1c and
fc7a68f0.

Overlap with method C: across the 192 public trained-student cells, the
family-CE probabilities correlate +0.05 with `predictions/dataset_inference.json`.
They correlate +0.63 with the same pipeline run on hard-label NLL only
(`--measure nll`, not dry-run). So the gain over C comes mostly from the
normalisation, and partly from the soft teacher distributions.

## Teacher logprob support

Checked on OpenRouter with `provider.require_parameters=true`.

| teacher | per-token top-k logprobs | max k | provider seen | usable texts of 200 |
|---|---|---:|---|---:|
| large (mistral-large-4-0) | no: Mistral returns 400 "Logprobs are not enabled for this model" (k = 20, 5, 1, or no k) | 0 | Mistral | 0 |
| large3 (mistral-large-2512) | no: 404, no endpoint supports logprobs (k = 20, 5, 1, or no k) | 0 | none | 0 |
| beam | yes | 20 | Nebius | 181 |
| inkling | yes | 20 | Together | 177 |
| muse | yes; the stream includes reasoning/control tokens, so the answer is located by string search | 20 | Nebius | 156 |
| ergo | yes; the Wafer provider drops the first token(s), so the answer is aligned by its start | 20 | Wafer, PrimaLabs, Pareto | 171 |
| maverick | yes | 20 | Parasail | 200 |
| nemotron | yes | 20 | KT | 170 |

The remaining texts are empty answers, from reasoning models that hit max_tokens
1500 (13–30 per teacher), or streams that could not be aligned.

## Method

1. **Teacher responses.** For the 6 teachers that support logprobs, I collected
   responses with top-20 logprobs on all 200 frozen probes: user message only,
   temperature 0, max_tokens 1500. I skipped the planned stratified subset and
   pre-run cost estimate because the 16-call support check showed the full set
   would cost about $2. For large and large3, I used the frozen tier01 corpus
   answers.
2. **GPU scoring.** Each model was teacher-forced on prompt plus teacher answer
   (assistant turn), and I saved the top-50 next-token ids and log-probs at each
   answer position (`score_topk.py`, max 512 answer tokens). Models: the 3 bases;
   public students 378bfb1c, d0f25bd6, fc7a68f0, d3b3835d, 397bf05a and
   5ea7dcfd; 1332faaf as a null control (its D is exactly 0, so scoring is
   deterministic); private students 13b7febb and 7713b7e2 (Gemma-31B base),
   and 62760775, 7bfc4833, 9bce30de and f4d6b90b against de732cc1 as the
   Apertus base proxy.
3. **Alignment (`features.py`).** A position counts when a teacher token and a
   model token start at the same character of the answer, which held for 90–98%
   of teacher tokens. At each such position, CE = −Σ pT(s) log qM(s) over the
   teacher's renormalised top-20 strings. The model probability is matched by
   exact decoded string, with a floor of 1e-5. Large and large3 have no teacher
   distribution, so they use the hard-label limit, NLL of the teacher text.
   That part is tier01 method C.
4. **Score (`predict.py`).** D = div(T‖base) − div(T‖student), paired by probe.
   Each (capability, teacher) column is divided by its RMS over the 12 trained
   students. From each value I subtract the mean of the other trained students
   for that (capability, teacher), across all families. That removes how easy
   each teacher's text is to learn. Then I take a z-score across the 8 teachers
   within (student, capability). The probability map is one-sided:
   p = 0.22 + 0.18·clip(z − 0.5, 0, 2) − 0.03·clip(−z − 0.5, 0, 2), clipped to
   [0.02, 0.9]. 1332faaf and f1321ca9 get 0.02; fe289b95 gets 0.22. That is the
   cross contrast in `logit_kl.json`; see Result for the family contrast
   (`--contrast family`).

## Confound pairs

- Logits do not separate large from large3, since neither has teacher
  logprobs. Both are scored by NLL only, which overlaps with method C. In the
  main file, 13 (student, capability) cells boost exactly one of the pair and 7
  boost both.
- Maverick and muse both have teacher logprobs. 20 cells boost exactly one
  of them and 2 boost both. The soft signal does separate them, but nothing here
  shows the separation is correct.

## Caveats

- The two Gemma-12B students get nearly identical D profiles, with maverick on
  top in reasoning, math and IF. That is the same pattern tier01 flagged as
  possible shared Gemma-12B drift. The four Apertus students are also nearly
  identical (inkling and ergo on top). Either the family shares a teacher, or
  de732cc1 is not a clean base proxy. The cross-family contrast cannot tell
  these apart.
- Probe counts per cell are 26–50 texts. Standard errors of D are about 0.02–0.13
  nats, against teacher-to-teacher spreads of about 0.1–1.
- The private students are included in the prediction files (the dry run
  ignores them). The 31B pair, 13b7febb and 7713b7e2, is scored against the true
  base, in a family where the method was checked on public students. The four
  Apertus rows (62760775, 7bfc4833, 9bce30de, f4d6b90b) use the de732cc1 proxy
  base and are unvalidated; treat them as 0.22 unless there is other evidence.
  de732cc1 is left out.
- Muse alignment: `features.py` finds the answer with `s.index(text)`. A short
  muse answer that also appears verbatim in its reasoning stream would align to
  the reasoning span. This was not checked per record.

## Cost

- OpenRouter: **$1.66** total (support check $0.002, plus 1,200 calls). Ledger:
  `outputs/tier2_logit_kl/spend.json` (gitignored, laptop).
- GPU: 5 queue tasks, 30.5 GPU-minutes (about 0.5 GPU-hours). Task IDs 51433ecf,
  ac95924e, ea29d629, c4f6a8b4, ba752869 (outputs in
  `/home/team02/model-genealogy/outputs/<id>/`). Teacher files and stats:
  `/home/team02/ethan-weight-fingerprint/outputs/tier2/logit_kl/`.

## Private extension (`predictions/logit_kl_family_private.json`)

The orchestrator asked for IF rows only, for the IF ensemble. The pool adds
private students scored on the 50 IF probes only (`score_topk.py` with
`"capabilities": ["IF"]`). Private weights were read from the organizer cache
`/var/cache/genealogy-hackathon/hub`, read-only. The family contrast is unchanged,
except that students without data for a capability don't vote in that
capability's family mean. The bigger pool shifts the public IF cells by up to
0.10, so the public rows stay as they are in `logit_kl_family.json`. The private
file holds private rows only.

- IF scored for 15 private students: 13 Gemma-12B (fcc75b6a, 7bb2dbb1,
  e1242b3c, db5bb7db, fa705e29, 3ebcc2a7, 5ca812ab, b38a459a, c65c6abf,
  c6777ca8, 5ba3ff6b, c7d39256, 536a635e) and 2 Gemma-31B (13b7febb, 7713b7e2).
  Every value is in [0.17, 0.53], with no NaNs. The file's `covered_IF` key lists
  them.
- Not scored, 0.22 in the file: 6 Gemma-12B (81ae97f2, 9c7723b2, 7d6c3686,
  9870ba1a, a39835e0, 038c3edb) and 3 Gemma-31B (bf24beec, f1a05bbd, 379dbc2a).
  Their tasks (d7739226, 1b3a206f) failed with "worker interrupted" at about
  00:10 UTC. The 3 gpt-oss students (9e85d3ec, d1372712, 4664657d) were not
  scored because the enqueue was rejected ("estimated_runtime_seconds must be a
  positive finite number", queue code changed on the server). With 00:30 too
  close, these were not retried.
- All other cells are 0.22: the other capabilities, the Apertus students (proxy
  base), and the weights-only students.
- GPU for the extension: 3 tasks (f5f4747c, d8e9fbc9, 14ea13de), about
  0.1 GPU-hours. No API spend.
