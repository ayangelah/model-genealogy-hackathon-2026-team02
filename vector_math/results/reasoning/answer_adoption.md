# Do students adopt their teacher's answers? Not runnable as designed

**Status: stopped before any GPU work.** The teacher answers show that the planned
score has no data for the teachers it is meant to detect, so the pass criteria could
not have been met whatever the students do. No scoring task was enqueued. Decided by
the user on 2026-12-05 after seeing the table below.

## Design (fixed in advance)

- 600 questions from TIGER-Lab/MMLU-Pro (revision b189ec76), seed 0, only items with
  exactly ten options: 300 from the math category ("math") and 300 from all categories
  except math and computer science ("reasoning", 12 categories). IDs and prompts:
  `adoption/questions.jsonl`.
- Eight teachers via OpenRouter, letter only, temperature 0, default reasoning,
  max_tokens 2000. One letter parsed per answer.
- Planned score for student S, capability c, teacher K: over the questions where K's
  answer differs from the plurality of teachers, the mean of
  log p_S(K's answer) − log p_base(K's answer), from next-token log-probabilities.
- Criteria: math, true teacher first for at least 4 of 6 students; reasoning, at least
  3 of 4; controls' top reasoning score clearly lower.

## What the teacher answers showed

4,800 calls, $6.99 of the $15 cap.

| teacher | parsed, math | parsed, reasoning | no visible answer (hit 2000 tokens) | failed calls | unparsed | minority answers, math | minority answers, reasoning |
|---|---|---|---|---|---|---|---|
| large | 252 | 204 | 144 | 0 | 0 | **0** | **0** |
| beam | 275 | 255 | 70 | 0 | 0 | **1** | **5** |
| muse | 212 | 205 | 174 | 0 | 9 | **0** | **8** |
| inkling | 265 | 239 | 96 | 0 | 0 | 0 | 4 |
| ergo | 276 | 265 | 59 | 0 | 0 | 2 | 4 |
| nemotron | 248 | 223 | 129 | 0 | 0 | 0 | 8 |
| maverick | 298 | 297 | 0 | 0 | 5 | 58 | 50 |
| large3 | 254 | 248 | 0 | 93 (rate limit) | 5 | 114 | 59 |

"Minority answer" = a parsed answer that differs from the plurality letter. The
plurality is the single most frequent parsed letter; it is defined for 285 math and
274 reasoning questions (the rest have a tie or fewer than three parsed answers).

Questions with non-unanimous teacher answers, among whichever teachers gave a parsed
letter: 155 of 300 math, 125 of 300 reasoning. Among questions where all eight
parsed: 81 of 151 math, 29 of 97 reasoning. Almost all of that disagreement comes
from maverick and large3.

## Why the test cannot run

- The true teachers of the six students are large (5 of the 10 student-capability
  cells), beam (4) and muse (1). large has **zero** minority answers in either
  capability; beam has 1 and 5; muse has 0 and 8. A minimum of 10 questions per score
  was fixed in advance, so none of the true teachers can be ranked.
- Only maverick and large3 have enough minority answers, and neither is the math or
  reasoning teacher of any of the six students.

## Cause

- The six teachers that reason before answering are nearly always right when they
  answer, so they agree with each other. large: 250 of 252 parsed math answers match
  the key. Among those six, a teacher differs from the most common answer of the
  other five on 0 to 2 math questions and 1 to 12 reasoning questions.
- Their missing answers are almost all cases where the 2000 tokens were used up on
  reasoning before any visible answer. Those are probably the hard questions, where
  disagreement would have been most likely, so the design loses exactly the items it
  needs.
- maverick and large3 answer without reasoning and are wrong much more often (large3:
  131 of 254 parsed math answers correct), which is why they supply the minority
  answers.

## What exists

- `adoption/questions.jsonl`, `adoption/teachers/teacher_<id>.jsonl` (answers,
  reasoning text, parse result, usage), `adoption/openrouter_cost.json`.
- Scripts in `src/experiments/vector_math_reasoning/`: `adoption_questions.py`,
  `adoption_teachers.py`, `adoption_score.py` (queue task, never run on a GPU; its
  prompt handling was checked on CPU for all ten models), `adoption_analyze.py`
  (exercised on random scores only).
- No local model was scored; there is no result about the students.

## If it is revisited

Not tested, in order of cost: re-ask the roughly 650 empty calls with a larger token
limit; use harder questions; or ask the teachers without reasoning, which would raise
disagreement but may not reflect how the distillation data was produced.
