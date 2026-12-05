# Method H: LLM DNA functional fingerprints (llm_dna)

Code is in `src/experiments/tier2_llm_dna/` (`embed.py`, `score.py`). Predictions are
`predictions/llm_dna.json` (main) plus the per-capability variants listed below.

## llm-dna 1.0.2 pipeline
Read from the wheel source (`dna/TextDNAExtractor.py`, `api.py`).
- Generates one answer per probe. The defaults are 100 random probes from
  squad/cqa/hs/wg/arc/mmlu at temperature 0.7.
- Embeds each answer with Qwen3-Embedding-8B. The raw output is kept.
- Keeps a 64-dim Matryoshka prefix of each embedding. A non-Qwen encoder gets a shared
  Gaussian random projection to 64 dims instead.
- Concatenates the probe slots in order, with zero rows for missing answers, and
  applies one Gaussian projection with unit-norm columns (seed 42) to 128 dims.
- The result is one DNA vector per model. It has no fitted parts and no final
  normalisation.

## Our implementation
- **No generation and no API calls.** We use the frozen tier01 corpus: our 200
  capability-labelled probes (150 pilot and 50 agentic), not the DNA probe set, with
  greedy student and base answers and temperature-0 teacher answers.
- **Encoder.** Qwen3-Embedding-8B is not in the shared cache, so we use
  BAAI/bge-base-en-v1.5 (cached, CPU). Answers are cut to 1,500 characters, as in
  tier01 style_clf.
- **No random projection.** The DNA pipeline is linear, so the projection only
  sketches the concatenated embedding. On our data, the 128-dim DNA cosine correlates
  only 0.58 with the exact cosine. The noise it adds (rms 0.097) is larger than the
  spread of the signal (sd 0.073). We therefore score the concatenated, L2-normalised
  answer embeddings directly. This is llm-dna's "concat" aggregation without the
  sketch.
- **Per student, base and capability, using only that capability's prompts.** We pair
  by prompt, using the pids that the student, the base and the teacher all answered,
  with at least 4 teachers on the pid. For each such prompt:
  - shift_p = x_student(p) − x_base(p);
  - the teacher direction is x_t(p) minus the mean over the teachers that answered p
    (teacher-centred).
- **Score and normalisation.**
  - The score is the cosine of the concatenated shift with the concatenated
    direction.
  - Each score is divided by the sd of its own capability and centred within the cell
    across teachers.
- **gpt-oss students.** We use the analysis channel against the teachers' reasoning
  traces. maverick and large3 have no traces, so for them we use the final channel
  against the final answers.
- **gpt-oss agentic.** base_gptoss has no agentic answers, so these cells get the
  0.22 prior. Nothing is pooled across capabilities.
- **Map to probability.** logit p = logit(0.22) + 0.5·clip(u,0,3) − 0.15·clip(−u,0,3),
  clipped to [0.02, 0.9]. In practice this gives about 0.15 to 0.56.
- **Fixed cells.** The gate gives 1332faaf, f1321ca9 and de732cc1 0.02 in every cell.
  fe289b95 gets 0.22.
- **Variants.** twin (student minus the mean of its trained siblings), raw (teacher
  minus base) and double (centred, then each teacher's mean over all students is
  removed) are implemented but were not dry-run.

## Key-free checks (`score.py --check`)
- Split-half reliability (odd vs even pids, centred scores) ranged from 0.38
  (d3b3835d) to 0.87 (Apertus students).
- A base with 30% of its answers replaced by teacher t's ranks t first in 120 of 120
  cells. This checks the plumbing only.

## Dry runs (9 public students)
The gate plus 0.22 elsewhere is the fair baseline, at 62.39. The all-0.22 constant
without the gate scores about 61.1.

| run | public | Δ vs gate+0.22 |
|---|---:|---:|
| centred, all caps (first build, gpt-oss agentic carried over from other caps) | 64.20 | +1.81 |
| **centred, all caps, strict per-capability** (`llm_dna.json`) | **64.21** | +1.81 |
| only reasoning (`llm_dna_only_reasoning.json`) | 64.54 | +2.15 |
| only math (`llm_dna_only_math.json`) | 62.58 | +0.18 |
| **only IF** (`llm_dna_only_IF.json`) | **66.24** | **+3.84** |
| only agentic (`llm_dna_only_agentic.json`) | 62.38 | −0.01 |
| IF + reasoning (`llm_dna_if_reasoning.json`) | 65.43 | +3.03 |
| gate + 0.22 baseline | 62.39 | 0 |

- **The per-capability gains do not add up.** Single-capability runs sum to +6.2, but
  all caps gives only +1.8, and IF + reasoning scores below IF alone. The server score
  is therefore not a plain mean of per-cell errors.
- **Choosing a cap subset on 9 students is selection on public.**
- **Per student**, the method helps the 12B pair and the gpt-oss pair. It hurts
  fc7a68f0 and d3b3835d in every capability: their base scores best under low
  constants, so they have few positive cells, the same pattern as tier01.

## Coverage
- Public: all 9.
- Private: 7 of 34.
  - Gemma-4 31B students 13b7febb and 7713b7e2 are scored against base_gemma.
  - Apertus students 62760775, 7bfc4833, 9bce30de and f4d6b90b are scored against
    de732cc1 as a base proxy.
  - de732cc1 is gated to 0.02.
- The other 27 private students are not in the file.

## Cost
- Embedding: about 2 minutes on server CPU, for 5,214 corpus texts and 1,400 private
  texts.
- No GPU tasks of our own. The private generations were enqueued separately at 22:08.
- API: $0.

## Caveats
- **The learnability bias survives teacher-centring.** Every Gemma-31B and Apertus
  student, and both 12B students, get beam as top agentic teacher. All 4 Apertus
  students get the same top teachers: muse, beam, large3 and beam. This is likely a
  shared pull from the base proxy, not 4 identical recipes. Twin and double centring
  remove it but are untested on public.
- **large and large3 (both Mistral) and maverick and muse (both Meta) are not
  separated** beyond what the embeddings give.
- **Server environment.** The login environment sets
  HF_HUB_CACHE=/var/cache/genealogy-hackathon/hub, which shadows HF_HOME. Run with
  `unset HF_HUB_CACHE` and `HF_HOME=/home/team02/hf-cache`.
- **Reproduce.** On the server, run
  `embed.py emb_corpus.npz`, then `embed.py emb_private.npz <label>=<task out>/<label>.jsonl ...`.
  Then run `score.py caps.json OUT emb_corpus.npz emb_private.npz [--only CAP ...]`.
  caps.json maps pid to capability from `prompts_{pilot,agentic}.jsonl`.
