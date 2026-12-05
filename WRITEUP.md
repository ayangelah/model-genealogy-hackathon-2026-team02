# Team02 results

![Public baseline scores](src/experiments/manifest_baseline/scores.svg)

| Forecast for every allowed teacher and capability | Public score / 100 |
| --- | ---: |
| Probability 0 | 50.000000 |
| Probability 0.125 | **58.985295** |
| Probability 0.5 | 48.832535 |

Same nine public students in every dry run. These are constant-prior controls,
not inferred teacher assignments. No private evaluation or official submission.
Server aggregate scores are reported directly, not averaged from per-student scores.

## Methods & Config

| Item | Setting / evidence |
| --- | --- |
| Manifest | https://llmgenealogy.com/v1/challenge; fetched 2026-12-05 20:03:50 UTC |
| Guide | https://llmgenealogy.com/guide; read published application bundle because browser host was unavailable |
| Roster | 42 students: 9 public, 33 private; all IDs present in local metadata |
| Allowed teachers | large, beam, inkling, muse, ergo, maverick, large3, nemotron |
| Roster correction | Removed stale llama405 from shared allowed-teacher metadata and README |
| Capabilities | reasoning, math, IF, agentic |
| Hypothesis | Sparse constant priors provide a stronger starting control than zero or 0.5 |
| Evaluation | Three public-only POST requests with dry_run=true; identical full public roster |
| Labels / leakage | No answer keys, teacher outputs, or student weights read in this experiment; best baseline selected on this public development set |
| Forecast semantics | Teacher-wide probability applies to all capabilities; independent probabilities do not imply exactly one teacher |
| Model loads / seeds | None; deterministic constant predictions |
| Hardware / runtime / cost | Local CPU API client; under one second for three dry runs; no GPU or OpenRouter calls |
| Assigned node check | Eight GPUs at 0 MiB and 0% utilization; controller active; queue empty |
| OpenRouter budget check | $0 spent, $500 remaining at check; no key needed for these controls |
| Deadline | 2026-12-06 02:30 UTC / December 5, 18:30 Pacific |
| Cooldown schedule | 1,800 seconds; 300 seconds from 02:00 UTC / 18:00 Pacific |
| Official submission | Requires all 42 students and explicit user approval; none sent |
| Existing independent work | Weight-fingerprint experiment remains separate; no answer keys opened, preserving its blind evaluation |

Implementation: `src/experiments/manifest_baseline/main.py`. Public score receipts
and full public student IDs: `src/experiments/manifest_baseline/results.json`.
Full manifest and submitted dry-run payloads: ignored
`outputs/manifest_baseline/2026-12-05-initial/`.

```sh
uv sync --locked --python 3.11
GENEALOGY_SERVER_URL=https://llmgenealogy.com uv run --env-file .env --locked python \
  src/experiments/manifest_baseline/main.py \
  --output outputs/manifest_baseline/NEW-RUN
```

The runner fetches the authoritative roster for each run, records local teacher
drift, and has no official-submission option. It stops on HTTP errors and reports
Retry-After without automatically retrying. Secrets remain in the ignored `.env`.
No claim of private-set performance or capability-specific identification yet.


## OMI-2 reference NLL (in progress)

| Item | Status |
| --- | --- |
| Scope | Eight non-Llama public students; Llama deferred pending access |
| Method | Mean completion NLL(reference) minus NLL(student), arXiv:2607.09692 §3.1 |
| References | Gemma 4 31B Instruct, Gemma 4 12B Instruct, GPT-OSS 20B; multi-layer weight evidence retained |
| Validation | Five model-format checks passed against built-in completion loss on short and long inputs |
| Outputs | All teacher responses, token-level losses and paired prompt scores retained |
| Scheduling | CPU-only teacher generation on server at concurrency 32; enqueue `ref-nll-*` GPU scoring tasks only after all 1,600 responses are saved; prior scores resumed |
| Blindness | Answer keys unopened; evaluate only after complete rankings are frozen |
| Reports | `src/experiments/reference_nll/in_progress.html` and `methods.html` |
| Artifacts | Local `outputs/reference_nll/`; server `/home/team02/clay-reference-nll/2026-12-05-omi2/` |


## Tier 0–1 teacher attribution (tier01, 2026-12-05)

Nine public students only, small probe sets, dry runs only (no official submission).
Every score is the server's public score on the same nine students.

**Shared setup.**
- **Probes:** 200 in total. 150 come from the vector_math pilot (GSM8K, OpenMathInstruct, StrategyQA, BBH, IFEval), reused read-only. 50 are agentic prompts from glaive function-calling, in `src/experiments/probes/` with sha256 `f361904d…`.
- **Teacher answers:** all 8 teachers through OpenRouter at temperature 0, max 2000 tokens, with reasoning traces kept where the API returned them.
- **Student and base answers:** the 8 text-capable public students and their 3 bases, generated greedily through the task queue.
- **Weights-only student:** fe289b95 has no generations, so it gets a constant 0.22.
- **Code:** `src/experiments/tier01*/`. Notes per method: `notes/<method>.md`. Dry-run log: `notes/results.md`.

**Scoring.** The formula is unpublished. Our dry runs fit a Brier-like score on whether each teacher is present in each (student, capability, teacher) cell, rescaled so that all-zero predictions score 50 (`notes/metric.md`). Constants of 0.2 and 0.25 score 61.08 and 61.11, so the best constant, about 0.22 (interpolated, not dry-run), is the bar every method has to beat.

| Method | Public score | Cost |
|---|---:|---|
| Constant 0.2 / 0.25 | 61.08 / 61.11 | none |
| A: style classifier (TF-IDF; gpt-oss scored on its reasoning traces) | 60.96 | CPU |
| B: part-of-speech templates (word n-gram baseline: 61.79) | 61.74 | CPU |
| C: dataset inference, as specified with base normalisation | 50.99 | about 25 GPU-minutes |
| C: shipped version, base-identical gate plus twin contrast | 62.17 | |
| D: identity probes | 61.64 | about 11 GPU-minutes |
| E: discriminator test | **63.43** | CPU |
| F: mixture correction of A and B | 63.20 | CPU |
| **Ensemble: mean of A–F** | **64.08** | |
| Ensemble: A–F with E weighted ×2 | 64.08 | |

OpenRouter spend for tier01: $0.22 for the agentic teacher answers. The pilot corpus was a teammate's run on the same key, costing $2.13.

**What worked.**
- **The base-identical gate, most of all.** 1332faaf and f1321ca9 answer word for word like their bases. Giving them 0.02 in every cell lifts each from about 89 to 99.9; the gate alone with a flat 0.283 elsewhere scores 62.30.
- **Identity probes.** d3b3835d and d0f25bd6 say they were "made by Mistral AI"; 378bfb1c says it is "Inkling … trained by Thinking Machines Lab". Their bases never do.
- **The discriminator test.** Comparing how distinguishable the student and its base are from each teacher gave the best single method.

**What did not work.**
- **Attribution on the 31B students.** Per student, the ensemble beats the best constant on the 12B pair (+8.4, +7.3), the gpt-oss pair (+3.0, +3.4) and the two copies (+2.8). It loses on fc7a68f0 (−9.6) and d3b3835d (−2.2). Those two score best under low constants, which suggests few positive cells, and the methods over-assign teachers to them. Not retuned, because there are only nine students.
- **Dataset inference as specified.** Fine-tuning lowers every student's loss on every teacher's text, so subtracting the base ranks how easy each teacher is to learn rather than which teacher was used.
- **Symmetric z-to-probability maps.** In B and C the shifts saturate and sum to zero across teachers, which pushes absent teachers to about 0.03.
- **Part-of-speech templates.** On teacher text they lost to plain word n-grams (held-out accuracy 0.28–0.78 vs 0.40–0.83).

**Unresolved.**
- **Maverick vs self-identification.** A, B, E and F put Maverick on top for the 12B students 378bfb1c and d0f25bd6. Those students identify as Inkling and Mistral, and C's comparison of the two students agrees with their self-identification. The Maverick signal may be drift that all Gemma-12B fine-tunes share; nine public students can't settle it.

**Token-count forecasts.** Probed on known-zero cells only (`notes/metric.md`). A correct `{"mean": 0}` scores 80 where probability 0 scores 100, so we send probabilities.

**Limits.**
- base_gptoss agentic answers arrived after A, B, E and F finished, so their gpt-oss agentic cells are prior fallbacks.
- The ensemble averages the inputs as they are. D gives the two copies 0.22 instead of 0.02, and F's nemotron 0.18 cells, which F asked to drop, are averaged in.
- The table above this section lists 42 students (33 private). The live manifest and `models.py` have 43 (34 private).
- Scores rank methods on nine public students and say little about the private split.
- No probe method was run on private students. In the proposed payload (`predictions/proposed_submission.json`), a private student whose weights equal its base (de732cc1, from a teammate's weight-delta table; numeric deltas only, no answer-key fields) gets 0.02, and the other 33 get 0.283 (the gate-only rule, which scored 62.30 on public).

## vector math: text style arrows

**Negative result.** A pilot of "style arrows" (how a student's writing style moves
away from its base model, compared with how each teacher's style differs from that
base) did not identify the right teacher reliably. It is not used for any forecast.

### Method

- Prompts: 150, seed 0. Math: 25 GSM8K test + 25 OpenMathInstruct-1 validation.
  Reasoning: 25 StrategyQA + 25 BIG-Bench Hard (the seven tasks with no listed options).
  IF: 50 IFEval, verbatim. Math and reasoning prompts ask for step-by-step reasoning.
  Agentic was not part of the pilot.
- Models: public students d3b3835d and fc7a68f0 with base `google/gemma-4-31B-it`
  @`842da3794eaa`; public students 397bf05a and 5ea7dcfd with base `openai/gpt-oss-20b`
  @`6cee5e81ee83`. Students at their pinned revisions. Greedy decoding, user message
  only, default chat template.
- Teachers: the eight allowed teachers through OpenRouter, temperature 0, no system
  message. Reasoning content stored separately and never used as answer text.
- Text: role tokens and tool-call syntax stripped; visible answer truncated to its first
  250 words.
- Three feature sets, kept separate: word unigram frequencies and part-of-speech
  3-gram frequencies on prose (LaTeX, code and JSON removed; top 2000 each by pooled
  count), and counts of LaTeX commands, markdown elements and code fences. Each
  feature is divided by its pooled standard deviation.
- Arrows, per capability and feature set: mean over prompts of (model − base). The
  shared direction is the mean of the eight teacher arrows; each teacher arrow is
  centred by subtracting it. For a student we report its coefficient on the shared
  direction and the cosine between its residual and each centred teacher arrow.
  Teacher arrows are computed separately against each base. 200 bootstrap resamples
  over prompts.
- A prompt is dropped for a whole group if any model in it gave an empty, errored or
  refused answer.

### Criteria fixed in advance, and outcomes

A cell is one student × capability × feature set. Chance of a given teacher ranking
in the top two of eight is 25%.

| Criterion | Outcome |
| --- | --- |
| 1. Teacher: for d3b3835d and fc7a68f0 (both distilled from `large` on every capability), `large` ranks first or second | Not met: 11 of 18 cells. d3b3835d: math 3/3, reasoning 3/3, IF 1/3. fc7a68f0: math 0/3 (ranks 3, 3, 4), reasoning 3/3, IF 1/3. `large3` ranks 3–8 in 17 of 18 cells |
| 2. Dose: shared-direction coefficient larger for d3b3835d (250M tokens) than fc7a68f0 (50M) | Fails in 9 of 9 cells. Ratio 0.46–1.00; the 50M student has the larger coefficient on math and reasoning |
| 3. Reliability: arrows of 397bf05a and 5ea7dcfd (identical recipes) agree | Met where testable. Cosine, unigram / POS / format: math 0.74 / 0.77 / 0.99, reasoning 0.68 / 0.64 / 0.98. IF not testable (1 prompt kept) |
| 4a. Capability: for those two, math prompts point at `beam`, IF prompts at `ergo` | Math fails in 6 of 6 cells (`beam` ranks 3–5). IF not testable |
| 4b. Size of their reasoning arrow relative to their math arrow (no reasoning distillation) | Not smaller: ratio 1.2–2.1 on unigram and POS, 0.82–0.86 on format, with 16 reasoning vs 32 math prompts kept |

The only consistent positive signal is on reasoning prompts, where `large` ranks first
or second for both Gemma students in all three feature sets.

### Protocol amendments

Both were made on 2026-12-05 at about 20:31 UTC, before any gpt-oss result or teacher
output had been analysed.

- A1: for the gpt-oss family only, `max_new_tokens` raised from 400 to 1500, because
  at 400 most outputs never reached the final-answer channel. The thinking channel was
  analysed as a separate, exploratory feature set; it does not change the outcomes
  above (twin agreement 0.72–0.92; `beam` still not in the top two on math).
- A2: OpenRouter `max_tokens` raised from 400 to 2000 with reasoning left at each
  model's default, so that reasoning teachers were not starved of a visible answer.
- The gpt-oss pair was first assumed to share the Gemma 4 31B base; their configs
  showed otherwise before any generation, and `openai/gpt-oss-20b` was used.
- `llama405` was never evaluated (no OpenRouter listing; later removed by the
  organizers).

### Limitations

- Prompt loss. Reasoning teachers often spent all 2000 tokens thinking and returned no
  visible answer (IF: `nemotron` 30 and `large` 24 of 50). Kept prompts: Gemma group
  45 math, 34 reasoning, 12 IF; gpt-oss group 32, 16, 1.
- Four students and two recipes only; no held-out students; no correction for the
  number of cells examined.
- Teacher text is what OpenRouter serves today, through several providers per model,
  and may differ from the text used to distil the students.
- Percentile bootstrap intervals are biased for some ratios; in two dose rows the
  point estimate lies just outside its interval.
- One cell is uninformative: on the 12 kept IF prompts both Gemma students differ
  from the base in the same single formatting count.

### Observation: unprompted tool calls from the gpt-oss students

With no tools offered and no system prompt, 397bf05a ended 36 of 150 outputs and
5ea7dcfd 54 of 150 in a function call (for example `to=functions.generate_text`)
instead of a final answer. The base `openai/gpt-oss-20b` did this on 0 of 150. Both
students' answer keys list agentic distillation from `large`, so this may be a trace
of that data, but the pilot did not test it.

### Reproduce

- Code, prompts, raw generations and results are on the team02 node under
  `/home/team02/model-genealogy/vector_math/` (not yet in this repository):
  `scripts/pilot/`, `data/pilot/` (see its README), `results/pilot.md`.
- Seed 0 for prompt sampling and bootstrap. transformers 5.25.0, torch 2.15.0,
  spaCy 3.8.18 with en_core_web_sm 3.8.0, numpy 2.4.6.
- Hardware and cost: three H100 GPUs for under 20 minutes per model family;
  OpenRouter spend $2.13 for the pilot.
