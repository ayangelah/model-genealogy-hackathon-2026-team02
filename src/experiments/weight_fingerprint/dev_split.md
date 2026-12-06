# Dev split: one opened answer key per family

Decided 2026-12-05 at the user's request, before any answer key was read.

## Which keys are opened

In each family, the trained public student with the lexicographically smallest id:

| Family | Dev (key opened) | Held out (key sealed) |
|---|---|---|
| gpt-oss-20b | 397bf0 | 5ea7dc |
| Gemma-12B | 378bfb | d0f25b |
| Gemma-31B | d3b383 | fc7a68 |

No other key is read. fe289b, 1332fa and f1321c stay sealed.

## Predictions under test (copied from calls_v3.json, calls.json, axis_check_results.txt)

| Dev | v3 call | v3 common top | v2 call | own-edit teacher order (v3 pulls) |
|---|---|---|---|---|
| 397bf0 | ergo | ergo | ergo | ergo, maverick, large, large3, nemotron, beam, muse, inkling |
| 378bfb | nemotron | nemotron | large | nemotron, large3, ergo, large, beam, maverick, muse, inkling |
| d3b383 | large3 or nemotron | nemotron | llama405 | nemotron, large3, maverick, large, ergo, beam, muse, inkling |

## How the result is read

- Per dev student: whether the v3 call matches (a pair matches if it contains the
  answer) and the answer's rank, 1 to 8, in the own-edit order. Chance is a 1/8 match
  and mean rank 4.5.
- 2 or 3 of 3 v3 matches: the head signal carries teacher information; keep it as one
  input and score the held-out students with it.
- 0 or 1 of 3: the head-only signal is not teacher-specific at this resolution; stop
  using it as a primary method.
- Three keys cannot settle whether siblings share a teacher; the held-out keys stay
  sealed for that.
