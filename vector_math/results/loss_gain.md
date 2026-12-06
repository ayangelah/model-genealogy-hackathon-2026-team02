# Loss gain per capability, base model as reference

## Pass criteria, written before any loss-gain task finished

Both are evaluated on the six public students (d3b3835d, fc7a68f0, d0f25bd6, 378bfb1c, 397bf05a, 5ea7dcfd) and both are reported.

1. **Centred gain** (fixed first, before any related result was seen). Gain = base loss minus student loss per text, averaged per teacher, minus the mean over the eight teachers within the capability.
   - Math: true teacher ranked first for at least 4 of 6 (large, large, large, beam, beam, beam).
   - Reasoning: true teacher ranked first for at least 3 of 4 (d3b3835d large, fc7a68f0 large, d0f25bd6 muse, 378bfb1c beam).
2. **Relative gain** (added second). Gain divided by the base loss, per text, then averaged per teacher.
   - Math: true teacher ranked first for at least 4 of 6.
   - Reasoning: true teacher ranked first for at least 3 of 4.
   - **This criterion was chosen after seeing a result:** on a teammate's separate math scores for seven public students (six of them the students above, on different prompts), the relative drop ranked the true math teacher first for 5 of 7, against 1 of 7 for the raw drop and 2 of 7 for a double-centred drop. It is therefore not independent of these students on math. It has not been looked at on reasoning.

Control, no pass bar: whether the best reasoning gain of 397bf05a and 5ea7dcfd (no reasoning teacher) is clearly smaller than the other four students'.

Results follow below once the tasks have finished.
