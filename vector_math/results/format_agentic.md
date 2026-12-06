# Structure habits on agentic answers

**Result: no student test was possible.** `data/pilot/gen/` holds agentic answers for the eight teachers only; no student and no base model has any. What can be shown is that the structure features separate seven of the eight teachers on held-out prompts.

## Method

- **Text:** raw files in `data/pilot/gen/`, 50 agentic prompts (a user request, a JSON list of available tools, and "Respond with your next step."). Visible text plus the API's structured tool-call field.
- **Features:** 31 proportions in 11 choice sets: response form; text before the call; text after the call; JSON layout; first key of the call object; key holding the arguments; code fence; one call or several; how tool names are quoted in prose; asks a question or not; leading newline. Tool names and argument values are not used.
- **Truncation:** none needed; the longest answers are far below 300 words.
- **Teacher vector:** mean over that teacher's answers, centred on the mean of the eight teachers. A set with no instance in an answer is left out of that answer's average.
- **Held-out check (teachers only):** teacher vectors are built from a random half of the prompts; each teacher's other half is treated as an unknown model and assigned to the nearest teacher by cosine. 1,000 random splits.
- CPU only. No base model, no students, no Hugging Face requests, no submissions.

## Held-out check

| Teacher | Identified as itself | Cosine to own vector (95% range) | Mistaken for |
|---|---|---|---|
| large | 100% | +0.90 (+0.70 to +0.98) | – |
| beam | 89% | +0.78 (+0.18 to +0.95) | muse 7% |
| inkling | 86% | +0.78 (+0.43 to +0.95) | ergo 14% |
| muse | 11% | +0.32 (+0.24 to +0.39) | beam 43%, large3 46% |
| ergo | 99% | +0.91 (+0.80 to +0.98) | – |
| maverick | 100% | +0.95 (+0.88 to +0.99) | – |
| large3 | 100% | +0.94 (+0.85 to +0.98) | – |
| nemotron | 100% | +0.97 (+0.93 to +0.99) | – |

- Seven teachers are recovered in 86% to 100% of splits. Chance is 12.5%.
- `muse` is recovered in 11%: it answers in prose 94% of the time and wrote a JSON call once, so most of its choice sets rest on one answer. It is mistaken for `beam` and `large3`, the other mostly-prose teachers.
- This shows the features carry teacher identity among teachers. It does not show that a student inherits them; the math version of this test separated teachers in its profiles and still failed on students (`format_math.md`).

## Teacher profiles

Percent within each choice set. `–` means the teacher never showed that choice set.

| Choice set: option | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|
| response_form: structured tool call (API field) | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| response_form: JSON call written in text | 28 | 12 | 34 | 2 | 64 | 74 | 46 | 60 |
| response_form: prose only | 40 | 88 | 40 | 94 | 34 | 26 | 54 | 40 |
| response_form: empty | 0 | 0 | 26 | 4 | 2 | 0 | 0 | 0 |
| text_before_call: text before | 37 | 100 | 41 | 100 | 6 | 97 | 100 | 0 |
| text_before_call: no text before | 63 | 0 | 59 | 0 | 94 | 3 | 0 | 100 |
| text_after_call: text after | 0 | 0 | 41 | 0 | 0 | 16 | 4 | 0 |
| text_after_call: no text after | 100 | 100 | 59 | 100 | 100 | 84 | 96 | 100 |
| json_layout: compact {"a":1} | 0 | 0 | 18 | 0 | 31 | 0 | 0 | 0 |
| json_layout: one line, spaced {"a": 1} | 48 | 17 | 53 | 0 | 31 | 32 | 4 | 10 |
| json_layout: multi-line indented | 52 | 83 | 29 | 100 | 38 | 68 | 96 | 90 |
| envelope_first_key: name | 100 | 83 | 76 | 0 | 91 | 0 | 9 | 0 |
| envelope_first_key: tool | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 87 |
| envelope_first_key: type | 0 | 0 | 0 | 0 | 0 | 81 | 0 | 0 |
| envelope_first_key: tool_call(s) wrapper | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 13 |
| envelope_first_key: other | 0 | 17 | 24 | 100 | 6 | 19 | 87 | 0 |
| argument_key: arguments | 21 | 83 | 53 | 0 | 66 | 0 | 4 | 90 |
| argument_key: parameters | 79 | 0 | 6 | 0 | 28 | 81 | 30 | 10 |
| argument_key: other/none | 0 | 17 | 41 | 100 | 6 | 19 | 65 | 0 |
| code_fence: ```json | 100 | 100 | 0 | 100 | 12 | 35 | 96 | 0 |
| code_fence: bare ``` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| code_fence: no fence | 0 | 0 | 100 | 0 | 88 | 65 | 4 | 100 |
| calls: one call | 100 | 100 | 100 | 100 | 100 | 92 | 100 | 100 |
| calls: several calls | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| tool_name_quoting_in_prose: backticks | 6 | 0 | 0 | 4 | 0 | 5 | 56 | 0 |
| tool_name_quoting_in_prose: double quotes | 0 | 0 | 0 | 0 | 0 | 77 | 0 | 0 |
| tool_name_quoting_in_prose: neither | 94 | 100 | 100 | 96 | 100 | 18 | 44 | 100 |
| question_or_act: asks a question | 56 | 38 | 44 | 35 | 22 | 18 | 32 | 85 |
| question_or_act: no question | 44 | 62 | 56 | 65 | 78 | 82 | 68 | 15 |
| leading_newline: starts with newline | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 58 |
| leading_newline: does not | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 42 |

Distinctive habits:

- **large:** the only teacher that uses the API's structured tool-call field (32%); JSON written in text is always in a ```` ```json ```` fence.
- **beam, muse:** mostly prose (88%, 94%) announcing the step without writing a call.
- **ergo:** bare JSON with no text before it, `name` first, often compact.
- **nemotron:** bare multi-line JSON with a `tool` key, usually starting with a newline; asks a question in 85% of its prose answers.
- **maverick:** prose, then a one-object call starting with `type` and using `parameters`; tool names in double quotes.
- **large3:** prose, then a fenced multi-line call inside a wrapper object; tool names in backticks.
- **inkling:** 26% empty visible answers; otherwise a mix of bare JSON and prose.

## Centred cosine between teachers

| | large | beam | inkling | muse | ergo | maverick | large3 | nemotron |
|---|---|---|---|---|---|---|---|---|
| large | +1.00 | +0.19 | -0.14 | -0.29 | +0.17 | -0.22 | -0.22 | -0.21 |
| beam | +0.19 | +1.00 | -0.32 | +0.33 | -0.32 | -0.37 | +0.14 | -0.40 |
| inkling | -0.14 | -0.32 | +1.00 | -0.48 | +0.64 | -0.19 | -0.63 | +0.23 |
| muse | -0.29 | +0.33 | -0.48 | +1.00 | -0.76 | -0.11 | +0.76 | -0.48 |
| ergo | +0.17 | -0.32 | +0.64 | -0.76 | +1.00 | -0.23 | -0.76 | +0.37 |
| maverick | -0.22 | -0.37 | -0.19 | -0.11 | -0.23 | +1.00 | +0.21 | -0.24 |
| large3 | -0.22 | +0.14 | -0.63 | +0.76 | -0.76 | +0.21 | +1.00 | -0.55 |
| nemotron | -0.21 | -0.40 | +0.23 | -0.48 | +0.37 | -0.24 | -0.55 | +1.00 |

`muse`, `large3` and `beam` sit together (prose-first); `ergo`, `inkling` and `nemotron` sit together (bare JSON).

## What is needed to finish

- Agentic generations for the students on prompts `p150` to `p199`, saved with the raw output so that any tool-call tokens are kept. For reference (B), the same from each student's base.
- Public students with a known agentic teacher: `d3b3835d`, `fc7a68f0` (large), `d0f25bd6` (large), `378bfb1c` (inkling), `397bf05a`, `5ea7dcfd` (large).
- A caution for that run: the teachers answered through an API where a structured tool-call field exists; a local student can only write text. The response-form set will need to treat a student's native tool-call tokens as the structured form, or be dropped.
- Feature extraction is by rule and was checked only against the profile table above.

Raw numbers: `vector_math/bases/fmt_agentic.json`. Scripts: `vector_math/bases/fmt_agentic.py`, `write_fmt_agentic_md.py`.
