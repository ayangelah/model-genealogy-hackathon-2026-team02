# Weight-space-programming reading test

Pre-registered 2026-12-05, before any artifact was read.

Question: can an LLM reader name a student's teachers by reading what its weight
edit does, as in "Sparks of Weight-Space Programming" (MIT CSAIL, 2026-11-02)?

## Artifacts (`wsp_read.py`)

For each trained public student, the top 4 singular directions of its edit in the
last three MLP `down_proj` layers (attention `o_proj` for gpt-oss), each pushed
through the student's own final norm and unembedding: 25 promoted and 25
suppressed tokens per direction, plus edit size per layer. Different from
`corpus_fp*`, which matched per-token head-row edits to teacher token counts.

- Sanity check: the same readout on base-weight directions must give readable
  token groups. gpt-oss base passed (function words vs digits and code vs proper
  names) before any student artifact was read.
- Controls under the same shuffled letters: the untrained copy 1332fa (zero edit)
  and a random-direction decoy projected through a Gemma-12B student's head.

## Reader

A fresh agent, not this session (which has seen several keys). It gets only the
letter-labelled artifacts, the sanity file, and short samples of each candidate
teacher's answers from the tier01 corpus. No server access, no repo, no keys, no
student ids, no student generations. Candidate teachers are the six key columns:
large, beam, inkling, muse, ergo, maverick.

Output per letter: "no signal", or a probability per teacher that it was used for
any capability.

## Score and pass rule

- Score: AUC over the 42 (trained public student, teacher) pairs; positive means
  the teacher has a nonzero entry in the student's key.
- Prior baseline: leave-one-out frequency of each teacher in the other six trained
  public keys.
- Pass: reader AUC above the prior AUC, and the reader says "no signal" for both
  controls.
- On a pass: run the same reader on the private students that `private_inherit.json`
  leaves without a key. On a fail: stop weight reading for teacher identity.

## Result (2026-12-05 23:51 UTC): FAIL

The reader abstained ("no signal") on six of the seven trained students and on
both controls. Its one reading, fe289b, ranked beam and inkling high, which was
right, and large low, which was wrong.

| | AUC |
|---|---|
| reader | 0.532 |
| prior (leave-one-out teacher frequency) | 0.579 |

Controls passed: both were marked "no signal". The reader's answer is in
`wsp_reader.json`.

The reader's observations:
- The strongest edit directions in every family carry hedging and reasoning-note
  tokens ("maybe", "Need", "final", "concise", "Hmm").
- These tokens appear in no teacher's final-answer sample, and they are shared by
  students with different keys.
- The rest is the base model's common-vs-rare token axis.

Under the pass rule, weight reading for teacher identity stops here.
