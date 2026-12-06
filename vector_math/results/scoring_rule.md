# Scoring rule, from 13 dry runs

All requests used `?dry_run=true`, one student per request, 5 s apart. No official submission was made. Raw responses: `vector_math/bases/dryruns.jsonl`.

Student `d3b3835d` (truth: `large` on all four capabilities, 250M tokens each) and control `1332faaf` (truth: nothing).

| Run | Prediction | Score | Change vs. reference | Fitted rule predicts |
|---|---|---|---|---|
| a | empty prediction | 50.0000 |  | 50.0000 |
| b | 4 true cells at 1.0 | 98.7327 |  | fitted (amount shortfall) |
| c1 | 4 true cells at 0.8 | 96.7834 | -1.9493 vs b | 96.7834 |
| c2 | 4 true cells at 0.5 | 86.5495 | -12.1832 vs b | 86.5495 |
| d1 | 4 true at 1.0 + wrong math:beam at 1.0 | 63.7061 | -35.0266 vs b | fitted (k) |
| d2 | 4 true at 1.0 + wrong math:beam at 0.5 | 89.9760 | -8.7567 vs b | 89.9760 |
| e | 3 true at 1.0, agentic omitted | 94.1640 | -4.5687 vs b | 94.1640 |
| f1 | true cells as amount mean 250 var 25 | 100.0000 | +1.2673 vs b | not modelled |
| f2 | true cells as amount mean 100 var 25 | 98.3079 | -0.4248 vs b | not modelled |
| f3 | true cells as amount mean 250 var 2500 | 99.9659 | +1.2333 vs b | not modelled |
| g | teacher-wide {large: 1.0} | 98.7327 | +0.0000 vs b | 98.7327 |
| k1 | control: empty | 100.0000 |  | 100.0000 |
| k2 | control: one wrong cell math:beam at 0.5 | 98.2031 | -1.7969 vs k1 | 98.2031 |

## What the numbers show directly

- **Empty scores 50 on a student with teachers and 100 on the control.**
- **True cells are scored quadratically in the probability.** The loss against run b is 48.73 × (1 − p)² at p = 0.8, 0.5 and 0 alike. Best is p = 1.
- **A wrong cell is also quadratic:** the loss at 1.0 is exactly 4.000 times the loss at 0.5 (35.03 vs 8.76).
- **A wrong cell naming a new teacher is expensive.** At 1.0 it costs 35.0 points on `d3b3835d`, against 4.57 for omitting one true cell.
- **Cells are not additive.** Omitting one true cell costs 4.57; omitting all four costs 48.73, not four times as much.
- **Teacher-wide `{"large": 1.0}` scores the same as four cells at 1.0.**
- **Amounts are worth little here and can hurt.** Probabilities alone top out at 98.73. Correct amounts (250, variance 25) reach 100.00. A wrong mean (100) scores 98.31, below probabilities alone. Correct mean with variance 2500 scores 99.97.

## Rule the numbers are consistent with

score = 100 − k × [ 50 × mean over the 8 teachers of (P_t − Y_t)² + 30 × mean over the 32 cells of (p − y)² ] − amount term

- p, y: predicted probability and 0/1 truth for a capability-teacher cell.
- P_t, Y_t: teacher-level versions, "is this teacher used for any capability". P_t behaves like the maximum of the teacher's four cell probabilities.
- k = 1.0000 on the control and 4.8733 on `d3b3835d`. The second equals 50 divided by the loss of the empty prediction (teacher + cell + amount parts), which is what makes empty score exactly 50.
- Amount term: 1.2673 points lost on `d3b3835d` when true cells carry no amount, whatever their probability. Its formula is not identified.

With k fitted on run d1 and the amount shortfall on run b, the rule reproduces runs a, c1, c2, d2, e, g and k2 to within 1.4e-14 points (last column).

In points on `d3b3835d`: a wrong or missed teacher costs 30.46 × error², each wrong or missed cell 4.57 × error². On the control: 6.25 and 0.9375.

## Not established

- One trained student and one control. The 50/30 weights and k = 50 / empty-loss are inferred, not documented; k on other students is untested.
- Maximum versus another combination (such as noisy-or) for the teacher-level probability: the runs cannot separate them.
- A second wrong cell for an already-wrong teacher, or a wrong capability for the right teacher, was not tested. The rule predicts only the small cell cost.
- The amount formula, and whether a 20-point amount weight exists. Variance 25 at the right mean cost nothing measurable.
- Private scoring is assumed to follow the same rule.
