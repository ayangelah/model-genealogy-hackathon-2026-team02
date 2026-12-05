# Dev split result (three opened keys)

Keys read 2026-12-05 after `dev_split.md` was pushed. Each key marks, per capability
(reasoning, math, IF, agentic), which teachers were used and how many million tokens.
A student is a mixture of teachers, not a single teacher. The keys list six teachers;
large3 and nemotron do not appear in any of the three.

| Dev | Teachers used (M tokens) | v3 call | Match | Rank of each used teacher in own-edit order |
|---|---|---|---|---|
| 397bf0 | beam math 100, ergo IF 96, large agentic 100 | ergo | yes | ergo 1, large 3, beam 6 |
| 378bfb | beam reasoning+math 250 each, inkling IF+agentic 250 each, maverick IF 100 | nemotron | no | beam 5, maverick 6, inkling 8 |
| d3b383 | large, all four capabilities, 250 each | large3 or nemotron | no | large 4 |

One match in three (ergo for 397bf0, also the gpt-oss common-edit top, so it may be
the shared axis landing on a used teacher by chance). Mean rank of used teachers: 4.7,
chance 4.5.

Verdict under the pre-registered reading: the head-only signal is not teacher-specific
at this resolution. It is not used as a primary method. The two teachers v3 favoured
most often (nemotron, large3) are absent from all three keys.
