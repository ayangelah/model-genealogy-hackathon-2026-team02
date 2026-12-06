# Old OMI-2 single-teacher baselines

| Item | Value |
| --- | --- |
| Base | Gemma-4-12B-it; three matched public students |
| Dataset | Existing old OMI-2 responses; eight teachers × 200 prompts |
| Prompt split | 128 training / 32 calibration / 40 test |
| Current state | Corrected GPU pilot queued; successful pilot gates eight baseline jobs |
| CPU preflight | All 1,600 token sequences match; 184 text attention targets; 21,331,968 FP32 adapter parameters |

Methods, reproducibility commands, assumptions, and limitations: README.md and
config.json. Results will be linked here after the queued tasks complete.

Initial source: 8fa7c62d8061b9718f36a9f080c0db4f256be84c. Corrected pilot and
training source: 9823af6d2f53d556235fef7ac0009c40aa09c7d9. Initial pilot
4bcaf6134a17409486d39e0f02c782e8 was superseded while still queued; no GPU
reservation or execution. Corrected pilot: 3bae0e860da34b84b597acec0c9cf592.
Continuation submits `omi2-shadow-{teacher}` through the shared queue only after
pilot success. Seven local tests and scoped Ruff/type checks pass. Repository-wide
type checks have pre-existing failures in other experiments. Browser UI review
was unavailable; shared HTML validation and local HTTP serving were verified.

## Completed results

| Student | Math teacher | NNLS teacher | Held-out relative residual |
| --- | --- | --- | ---: |
| 1332faaf | None | None | 0.0000 |
| 378bfb1c | beam | beam | 0.0957 |
| d0f25bd6 | large | beam | 0.0865 |

Reports: final_report.html; methods.html. Curated results and task provenance: results/evaluation.json. Raw scores and resumable adapters remain in authoritative queue task outputs.
