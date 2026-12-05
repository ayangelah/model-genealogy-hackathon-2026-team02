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

