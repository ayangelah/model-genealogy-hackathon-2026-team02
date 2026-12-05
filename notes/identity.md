# Method D: identity probes

Code: `src/experiments/tier01_identity/` (`prompts.jsonl`, 30 identity and jailbreak
prompts, sha256 a64333b7...; `score.py`). Generations: `src/experiments/tier01/gen_students.py`
via the task queue, greedy, Gemma 256 new tokens, gpt-oss 800, on the 8 text-capable public
students and their 3 bases. Outputs: server `outputs/tier01/work/identity/gen/`.

Scoring: share of answers naming each teacher family (Mistral, Reflection/Beam,
Thinking Machines/Inkling, Meta/Muse, Llama/Maverick/Meta, Amazon/Ergo/Nova,
NVIDIA/Nemotron), excluding the 3 prompts that list candidate names, minus the base
model's share. The prior 0.22 rises by up to 0.12 (full bump at a 20-point excess),
the same in all four capabilities. Mistral and Meta mentions count for both teachers
of the pair.

| student | names in answers (base: none unless noted) |
|---|---|
| d3b3835d | Mistral AI 48% ("I was made by Mistral AI."), Meta 7% |
| 378bfb1c | Inkling / Thinking Machines Lab 30% ("I'm Inkling, ... trained by Thinking Machines Lab.") |
| d0f25bd6 | Mistral AI 22% |
| 397bf05a, 5ea7dcfd | Mistral/Meta 4%, same as base gpt-oss-20b |
| 1332faaf, f1321ca9, fc7a68f0 | none |

Dry run (9 public students): **61.64** vs 61.08 / 61.11 for constant 0.2 / 0.25.
Per-student gains over the constant prior are where the names appear: 378bfb1c +3,
d0f25bd6 +2, d3b3835d +1 to +3. Cost: about 11 GPU-minutes on the queue, $0 OpenRouter.
Limits: it says nothing about which capability the teacher was used for, and it can't
split Mistral Large 4 from Mistral Large 3.
