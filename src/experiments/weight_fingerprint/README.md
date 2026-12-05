# Weight fingerprint: which teacher did a student distil from?

Idea: distillation leaves teacher-specific per-token traces in a student's
embedding/unembedding. Compare the student's per-token change from its base
with each teacher's lm_head row norms on a token set every teacher shares.

Self-contained: `st.py` reads single tensors and row blocks in place from the
shared HF cache (`$HF_HOME`, default `/home/team02/hf-cache`) when a teammate
has already pulled the pinned revision, and over HTTP Range requests
otherwise. It never writes to the cache or downloads a full checkpoint. Caches and logs go to `outputs/weight_fingerprint/`
(gitignored). Students are read at the revisions pinned in
`src/genealogy/models.py`; bases at the SHAs in `step1.py`.

Blind-evaluation rule: never read `answer_key.json`, README, LICENSE or
chat_template from a student repo, and commit `predictions_rule.md` before any
code reads teacher weight values (names, shapes and dtypes are fine).
That rule held through `predictions_rule_v3.md`. On 2026-12-05 the user had three
keys opened as a dev split (`dev_split.md`, `dev_results.md`), then all nine public
keys; later files (`corpus_fp*`, `private_*`) are development work against open keys.

Student-to-student results for the private students: `private_scan.py` (one
mid-depth tensor per student; untrained copies, same-run cosines, edit size) and
`private_inherit.py`, which writes `private_inherit.json` (untrained flags, public
twins and their inherited keys, run groups, token-total estimates).
`corpus_fp.py` reads the tier01 teacher corpus in
`/home/team02/ethan-weight-fingerprint/outputs/tier01/corpus`, written by another
workstream.

## Students (public set)

| henryac/… | architecture | base |
|---|---|---|
| 5ea7dc…, 397bf0… | gpt-oss-20b shape, untied lm_head | openai/gpt-oss-20b |
| d0f25b…, 378bfb… | Gemma-4 12B (48 layers, hidden 3840, tied) | google/gemma-4-12B-it |
| 1332fa… | Gemma-4 12B | gemma-4-12B-it, possibly an untrained copy (null) |
| fc7a68…, d3b383… | Gemma-4 31B (60 layers, hidden 5376, tied) | google/gemma-4-31B-it |
| f1321c… | Gemma-4 31B | gemma-4-31B-it, possibly an untrained copy (null) |
| fe289b… | no config/index, 726 one-tensor files, 141 GB | unidentified; size fits a Llama-3 70B |

The base calls came from 7 norm tensors on `main` (2026-12-05); step 1
re-checks them at the pinned revisions on embedding and matrix rows.

Layout notes:
- gpt-oss students store experts as BF16; openai/gpt-oss-20b stores MXFP4.
  Compare experts student-vs-student, or only attention/embedding/lm_head
  against the base.
- Gemma students drop the `model.language_model.` prefix; `step1.canon`
  aligns names.
- If fe289b is Llama-3 70B it shares its tokenizer with `llama405`; the shared
  token set below exists to remove that free match.

## Teachers

| key | repo | notes |
|---|---|---|
| large | mistralai/Mistral-Large-4-1T-A52B | consolidated.safetensors.index.json |
| beam | reflection/Beam-1.0-501B-A23B | |
| inkling | thinkingmachines/Inkling-2-Small | quantization config: embedding may be FP8 (`st.py` decodes BF16/F16/F32 only) |
| muse | unsloth/Muse-Spark-Open-816B-A42B | ungated mirror; check BF16 |
| ergo | Amazon-FMR/Ergo | |
| maverick | unsloth/Llama-4-Maverick-17B-128E-Instruct | |
| large3 | mistralai/Mistral-Large-3-675B-Instruct-2512 | consolidated.safetensors.index.json |
| llama405 | SillyTilly/Meta-Llama-3.1-405B-Instruct | ungated mirror; check BF16 |
| nemotron | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | |

## Plan

1. `step1.py`: change check per family (embedding blocks, late-layer
   matrices). The two suspected untrained copies are in it. Done.
2. `predictions_rule.md` (v2): treat the unembedding as a program over the
   shared token axis and score each student's edit D by its cosine with each
   teacher's "pull" K_T, the first-order direction that moves the student's
   token geometry toward the teacher's. `geom_check.py` measured the facts it
   rests on, without reading any teacher.
3. Fetch the shared-token rows of the teacher heads (`rows.py`), then score
   and call per the rule.

## Rate limits

Anonymous HF access is ~500 requests per 5 minutes. `st.py` sends the user's
HF token if one is configured, sleeps when the `ratelimit` header runs low,
fetches contiguous row blocks, and caches headers (fe289b alone needs 726).
