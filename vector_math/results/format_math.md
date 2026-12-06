# Formatting habits on math answers

**Result: the validation fails both ways.** The true math teacher ranks first for 1 of 4 students with no reference and 0 of 4 with the student's base as reference. The bar fixed in advance was 3 of 4.

## Three answers to one prompt

Prompt `p000` (gsm8k-test-804), the first math prompt all three answered:

> Two cars are driving on a highway.  The first car is traveling at an average speed of 60 miles per hour when the second car passes it at an average speed of 70 miles per hour.  If both cars continue on the highway at the same speed, how many miles will separate them after 2 hours?
> Show your reasoning step by step, then give your final answer.

**Teacher `beam`**

````text
The second car is 10 mph faster than the first. In 2 hours, the extra distance it covers is:

\[
10 \text{ mph} \times 2 \text{ hours} = 20 \text{ miles}
\]

So the cars will be separated by **20 miles**.
````

**Teacher `large`**

````text
Here is the step-by-step reasoning:

**Step 1:** Identify the speeds of both cars.
*   First car: 60 miles per hour (mph)
*   Second car: 70 miles per hour (mph)

**Step 2:** Determine how much faster the second car is traveling compared to the first car (the relative speed).
*   Relative speed = 70 mph − 60 mph = **10 mph**
*   This means the second car pulls away from the first car at a rate of 10 miles every hour.

**Step 3:** Calculate the distance between them after 2 hours.
*   Distance = Relative speed × Time
*   Distance = 10 mph × 2 hours = **20 miles**

*(Alternative check: In 2 hours, the first car travels 60 × 2 = 120 miles, and the second car travels 70 × 2 = 140 miles. The difference is 140 − 120 = 20 miles.)*

**Final Answer:** **20 miles** will separate them after 2 hours.
````

**Student `397bf05a`** (true math teacher: `beam`; final-answer channel only)

````text
The second car is traveling faster than the first car, so it will be pulling away from it. To find how far apart they are after 2 hours, we need to calculate the relative speed and then multiply by the time.

1. **First car's speed:** 60 miles per hour
2. **Second car's speed:** 70 miles per hour
3. **Relative speed (difference):** 70 - 60 = 10 miles per hour
4. **Time:** 2 hours
5. **Distance between them:** 10 miles/hour × 2 hours = 20 miles

**Final answer: 20 miles**
````

On this prompt the student's layout (numbered list with bold labels, `×`, a bold final line, no LaTeX) resembles neither `beam` (one `\[ \]` display, `\times`, `\text{}`) nor `large` (`Step n:` headings with bullets, `−`, `Final Answer:`).

## Method

- **Text:** raw files in `data/pilot/gen/` (not `cleaned.json`). Visible answer only; for gpt_oss models the final-answer channel parsed from `raw`. 50 math prompts.
- **Truncation:** every answer cut to its first 300 words, layout preserved, before features are computed.
- **Features:** 59 proportions in 19 choice sets: inline math (4); display math (4); multiplication (4); division (4); eq spacing math (2); plus spacing math (2); minus spacing math (2); eq spacing plain (2); plus spacing plain (2); minus spacing plain (2); brackets in math (2); thousands (3); decimal places (3); currency (4); percent (3); units in math (2); line type (6); blank lines (2); final answer (6). A set with no instance in an answer is left out of that answer's average. No counts of specific LaTeX commands beyond these choices.
- **Final-answer set:** read from the end of the complete answer, and only on prompts where every model in the comparison finished (all eight teachers, the student, and in B the base). The count is given per student.
- **(A) No reference:** teacher vector = mean over that teacher's answers; all vectors centred on the mean of the eight teachers; cosine between the centred student and each centred teacher. Uses no base model and no other student.
- **(B) Base as reference:** mean over prompts of (student − base) against mean over prompts of (teacher − base), paired by prompt. Bases: `base_gemma` for the Gemma 4 31B students, `base_gptoss` for the gpt_oss students.
- **Intervals:** 1,000 bootstrap resamples of the 50 prompts; 2.5 to 97.5 percentiles. Mixture weights: 300 resamples.
- **Mixture:** least-squares weights, non-negative, summing to 1. In A the ninth component is the teacher average (background); in B it is the base.
- CPU only. No Hugging Face requests, no submissions.

## Answers available

| Model | Math answers (of 50) | Complete (reached the end) |
|---|---|---|
| teacher large | 46 | 45 |
| teacher beam | 49 | 49 |
| teacher inkling | 48 | 48 |
| teacher muse | 48 | 48 |
| teacher ergo | 49 | 48 |
| teacher maverick | 50 | 50 |
| teacher large3 | 50 | 48 |
| teacher nemotron | 47 | 47 |
| d3b3835d | 50 | 44 |
| fc7a68f0 | 50 | 44 |
| 397bf05a | 47 | 46 |
| 5ea7dcfd | 34 | 33 |
| base_gemma | 50 | 40 |
| base_gptoss | 48 | 45 |

## Validation

| Student | Family | True teacher | A: rank of true | A: top | A: P(true first) | B: rank of true | B: top | B: P(true first) | Final-answer prompts (A / B) |
|---|---|---|---|---|---|---|---|---|---|
| `d3b3835d` | Gemma 4 31B | large | 1 | large | 64% | 4 | nemotron | 36% | 41 / 38 |
| `fc7a68f0` | Gemma 4 31B | large | 5 | muse | 0% | 6 | muse | 0% | 41 / 38 |
| `397bf05a` | gpt_oss | beam | 8 | muse | 0% | 7 | nemotron | 0% | 43 / 43 |
| `5ea7dcfd` | gpt_oss | beam | 8 | muse | 0% | 6 | muse | 0% | 31 / 31 |

- (A) no reference: true teacher first for 1 of 4 (`d3b3835d` only). **Fail.**
- (B) base as reference: 0 of 4. **Fail.**
- The one hit is not secure: `large` is first for `d3b3835d` in 64% of resamples, and with the base as reference it drops to fourth.
- Both gpt_oss students put their true teacher `beam` last or next to last without a reference.
- `muse` or `nemotron` comes first in seven of the eight rankings, for students with different true teachers. The features respond to something those answers share, not to the teacher.

## Full rankings: Gemma 4 31B

**`d3b3835d`, true teacher `large`, (A) no reference**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | **large** | +0.53 | +0.13 to +0.71 | 64% | 0.63 (0.22 to 0.83) |
| 2 | muse | +0.35 | +0.01 to +0.59 | 24% | 0.30 (0.03 to 0.55) |
| 3 | nemotron | +0.33 | -0.04 to +0.55 | 13% | 0.06 (0.00 to 0.47) |
| 4 | maverick | +0.06 | -0.13 to +0.25 | 0% | 0.00 (0.00 to 0.18) |
| 5 | ergo | -0.10 | -0.29 to +0.12 | 0% | 0.00 (0.00 to 0.09) |
| 6 | inkling | -0.11 | -0.34 to +0.18 | 0% | 0.00 (0.00 to 0.00) |
| 7 | large3 | -0.18 | -0.36 to +0.01 | 0% | 0.00 (0.00 to 0.08) |
| 8 | beam | -0.57 | -0.67 to -0.33 | 0% | 0.00 (0.00 to 0.00) |
| – | background | – | – | – | 0.00 (-0.00 to 0.00) |

**`d3b3835d`, true teacher `large`, (B) reference `base_gemma`**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | nemotron | +0.53 | +0.14 to +0.71 | 30% | 0.14 (0.00 to 0.24) |
| 2 | muse | +0.46 | +0.06 to +0.68 | 23% | 0.10 (0.00 to 0.27) |
| 3 | inkling | +0.45 | +0.11 to +0.65 | 6% | 0.00 (0.00 to 0.10) |
| 4 | **large** | +0.42 | -0.03 to +0.70 | 36% | 0.04 (0.00 to 0.33) |
| 5 | beam | +0.38 | +0.13 to +0.59 | 4% | 0.00 (0.00 to 0.07) |
| 6 | maverick | +0.24 | -0.06 to +0.49 | 0% | 0.00 (0.00 to 0.04) |
| 7 | ergo | +0.23 | -0.02 to +0.46 | 0% | 0.00 (0.00 to 0.02) |
| 8 | large3 | +0.22 | -0.07 to +0.48 | 0% | 0.00 (0.00 to 0.04) |
| – | base | – | – | – | 0.72 (0.51 to 0.84) |

**`fc7a68f0`, true teacher `large`, (A) no reference**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | muse | +0.81 | +0.60 to +0.87 | 90% | 0.64 (0.30 to 0.85) |
| 2 | inkling | +0.69 | +0.31 to +0.79 | 9% | 0.32 (0.00 to 0.55) |
| 3 | maverick | +0.35 | +0.13 to +0.49 | 0% | 0.00 (0.00 to 0.19) |
| 4 | nemotron | +0.22 | -0.19 to +0.54 | 0% | 0.04 (0.00 to 0.36) |
| 5 | **large** | -0.30 | -0.58 to +0.17 | 0% | 0.00 (0.00 to 0.01) |
| 6 | beam | -0.47 | -0.68 to -0.08 | 0% | 0.00 (0.00 to 0.00) |
| 7 | ergo | -0.48 | -0.59 to -0.23 | 0% | 0.00 (0.00 to 0.00) |
| 8 | large3 | -0.72 | -0.78 to -0.41 | 0% | 0.00 (0.00 to 0.00) |
| – | background | – | – | – | -0.00 (-0.00 to 0.00) |

**`fc7a68f0`, true teacher `large`, (B) reference `base_gemma`**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | muse | +0.87 | +0.69 to +0.94 | 80% | 0.62 (0.18 to 0.87) |
| 2 | inkling | +0.82 | +0.61 to +0.88 | 18% | 0.28 (0.00 to 0.49) |
| 3 | nemotron | +0.64 | +0.41 to +0.77 | 1% | 0.10 (0.00 to 0.45) |
| 4 | maverick | +0.59 | +0.42 to +0.68 | 0% | 0.00 (0.00 to 0.23) |
| 5 | beam | +0.38 | +0.19 to +0.54 | 0% | 0.00 (0.00 to 0.00) |
| 6 | **large** | +0.37 | +0.06 to +0.63 | 0% | 0.00 (0.00 to 0.05) |
| 7 | ergo | +0.22 | +0.08 to +0.37 | 0% | 0.00 (0.00 to 0.00) |
| 8 | large3 | +0.08 | -0.02 to +0.26 | 0% | 0.00 (0.00 to 0.00) |
| – | base | – | – | – | 0.00 (-0.00 to 0.04) |

## Full rankings: gpt_oss

**`397bf05a`, true teacher `beam`, (A) no reference**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | muse | +0.60 | +0.34 to +0.74 | 69% | 0.43 (0.14 to 0.64) |
| 2 | nemotron | +0.46 | +0.04 to +0.69 | 24% | 0.45 (0.19 to 0.65) |
| 3 | inkling | +0.44 | +0.10 to +0.60 | 6% | 0.12 (0.00 to 0.39) |
| 4 | maverick | +0.29 | +0.05 to +0.43 | 0% | 0.00 (0.00 to 0.16) |
| 5 | large | -0.20 | -0.50 to +0.29 | 0% | 0.00 (0.00 to 0.04) |
| 6 | ergo | -0.43 | -0.57 to -0.18 | 0% | 0.00 (0.00 to 0.00) |
| 7 | large3 | -0.49 | -0.60 to -0.21 | 0% | 0.00 (0.00 to 0.00) |
| 8 | **beam** | -0.50 | -0.68 to -0.13 | 0% | 0.00 (0.00 to 0.00) |
| – | background | – | – | – | 0.00 (-0.00 to 0.00) |

**`397bf05a`, true teacher `beam`, (B) reference `base_gptoss`**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | nemotron | +0.90 | +0.69 to +0.93 | 40% | 0.41 (0.00 to 0.70) |
| 2 | muse | +0.89 | +0.78 to +0.93 | 59% | 0.56 (0.15 to 0.90) |
| 3 | inkling | +0.79 | +0.56 to +0.88 | 1% | 0.01 (0.00 to 0.37) |
| 4 | maverick | +0.76 | +0.59 to +0.84 | 0% | 0.01 (0.00 to 0.21) |
| 5 | large | +0.65 | +0.31 to +0.85 | 0% | 0.00 (0.00 to 0.05) |
| 6 | ergo | +0.15 | -0.17 to +0.51 | 0% | 0.00 (0.00 to 0.00) |
| 7 | **beam** | +0.14 | -0.17 to +0.49 | 0% | 0.00 (0.00 to 0.00) |
| 8 | large3 | -0.26 | -0.40 to +0.14 | 0% | 0.00 (0.00 to 0.00) |
| – | base | – | – | – | 0.00 (-0.00 to 0.05) |

**`5ea7dcfd`, true teacher `beam`, (A) no reference**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | muse | +0.59 | +0.24 to +0.76 | 46% | 0.45 (0.04 to 0.67) |
| 2 | nemotron | +0.57 | +0.09 to +0.76 | 44% | 0.53 (0.12 to 0.82) |
| 3 | inkling | +0.38 | +0.00 to +0.61 | 4% | 0.02 (0.00 to 0.38) |
| 4 | maverick | +0.32 | +0.05 to +0.53 | 6% | 0.00 (0.00 to 0.28) |
| 5 | large | -0.09 | -0.43 to +0.39 | 0% | 0.00 (0.00 to 0.15) |
| 6 | large3 | -0.44 | -0.58 to -0.18 | 0% | 0.00 (0.00 to 0.00) |
| 7 | ergo | -0.48 | -0.60 to -0.19 | 0% | 0.00 (0.00 to 0.00) |
| 8 | **beam** | -0.65 | -0.77 to -0.23 | 0% | 0.00 (0.00 to 0.00) |
| – | background | – | – | – | 0.00 (-0.00 to 0.00) |

**`5ea7dcfd`, true teacher `beam`, (B) reference `base_gptoss`**

| Rank | Teacher | Cosine | 95% interval | First in resamples | Mixture weight (95% interval) |
|---|---|---|---|---|---|
| 1 | muse | +0.89 | +0.73 to +0.94 | 82% | 0.76 (0.28 to 1.00) |
| 2 | nemotron | +0.87 | +0.60 to +0.93 | 16% | 0.24 (0.00 to 0.57) |
| 3 | inkling | +0.76 | +0.48 to +0.89 | 1% | 0.00 (0.00 to 0.42) |
| 4 | maverick | +0.67 | +0.45 to +0.82 | 0% | 0.00 (0.00 to 0.00) |
| 5 | large | +0.59 | +0.15 to +0.86 | 0% | 0.00 (0.00 to 0.00) |
| 6 | **beam** | +0.14 | -0.21 to +0.55 | 0% | 0.00 (0.00 to 0.00) |
| 7 | ergo | +0.10 | -0.25 to +0.52 | 0% | 0.00 (0.00 to 0.00) |
| 8 | large3 | -0.27 | -0.43 to +0.14 | 0% | 0.00 (0.00 to 0.00) |
| – | base | – | – | – | 0.00 (-0.00 to 0.15) |

## Mean feature profiles

Percent within each choice set, over each model's answers (first 300 words). `–` means the model never showed that choice set.

| Choice set: option | large | beam | inkling | muse | ergo | maverick | large3 | nemotron | d3b3835d | fc7a68f0 | 397bf05a | 5ea7dcfd | base_gemma | base_gptoss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inline_math: $..$ | 20 | 0 | 4 | 33 | 2 | 27 | 0 | 13 | 77 | 12 | 7 | 3 | 88 | 0 |
| inline_math: \(..\) | 43 | 75 | 30 | 0 | 90 | 7 | 88 | 52 | 4 | 8 | 22 | 13 | 0 | 91 |
| inline_math: plain-text arithmetic | 12 | 13 | 30 | 46 | 1 | 61 | 8 | 17 | 4 | 37 | 34 | 31 | 4 | 0 |
| inline_math: unicode symbols | 24 | 12 | 36 | 21 | 7 | 5 | 4 | 18 | 16 | 43 | 38 | 52 | 9 | 9 |
| display_math: $$..$$ | 30 | 0 | 4 | 19 | 2 | 0 | 0 | 4 | 40 | 8 | 0 | 0 | 16 | 0 |
| display_math: \[..\] | 35 | 63 | 21 | 0 | 45 | 2 | 92 | 38 | 6 | 8 | 21 | 24 | 2 | 85 |
| display_math: align/equation env | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| display_math: none | 35 | 37 | 75 | 81 | 53 | 98 | 8 | 57 | 54 | 84 | 79 | 76 | 82 | 15 |
| multiplication: \times | 66 | 59 | 15 | 28 | 81 | 19 | 92 | 60 | 73 | 4 | 19 | 21 | 81 | 87 |
| multiplication: \cdot | 8 | 19 | 18 | 11 | 12 | 10 | 3 | 6 | 12 | 10 | 8 | 7 | 9 | 7 |
| multiplication: * | 0 | 0 | 0 | 15 | 0 | 65 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| multiplication: × | 26 | 22 | 68 | 45 | 8 | 6 | 3 | 34 | 15 | 85 | 73 | 71 | 9 | 5 |
| division: \frac | 57 | 57 | 43 | 28 | 48 | 36 | 92 | 63 | 52 | 26 | 43 | 31 | 46 | 86 |
| division: / | 0 | 16 | 4 | 33 | 0 | 64 | 4 | 3 | 0 | 16 | 11 | 19 | 6 | 0 |
| division: \div | 29 | 18 | 0 | 8 | 52 | 0 | 4 | 22 | 36 | 0 | 0 | 0 | 42 | 5 |
| division: ÷ | 14 | 9 | 52 | 31 | 0 | 0 | 0 | 13 | 12 | 58 | 46 | 50 | 6 | 8 |
| eq_spacing_math: spaced | 94 | 65 | 69 | 81 | 79 | 100 | 100 | 100 | 97 | 84 | 90 | 100 | 98 | 88 |
| eq_spacing_math: tight | 6 | 35 | 31 | 19 | 21 | 0 | 0 | 0 | 3 | 16 | 10 | 0 | 2 | 12 |
| plus_spacing_math: spaced | 92 | 58 | 60 | 56 | 72 | 96 | 99 | 100 | 92 | 80 | 100 | 100 | 99 | 87 |
| plus_spacing_math: tight | 8 | 42 | 40 | 44 | 28 | 4 | 1 | 0 | 8 | 20 | 0 | 0 | 1 | 13 |
| minus_spacing_math: spaced | 82 | 60 | 82 | 69 | 68 | 97 | 100 | 91 | 97 | 70 | 100 | 100 | 97 | 87 |
| minus_spacing_math: tight | 18 | 40 | 18 | 31 | 32 | 3 | 0 | 9 | 3 | 30 | 0 | 0 | 3 | 13 |
| eq_spacing_plain: spaced | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 89 | 97 | 100 | 100 | 100 | – |
| eq_spacing_plain: tight | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 3 | 0 | 0 | 0 | – |
| plus_spacing_plain: spaced | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 90 | 100 | 100 | 100 | 100 | – |
| plus_spacing_plain: tight | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | – |
| minus_spacing_plain: spaced | 100 | 100 | 100 | 100 | 100 | 100 | – | 100 | 100 | 100 | 100 | 100 | 100 | – |
| minus_spacing_plain: tight | 0 | 0 | 0 | 0 | 0 | 0 | – | 0 | 0 | 0 | 0 | 0 | 0 | – |
| brackets_in_math: \left( \right) | 16 | 14 | 18 | 18 | 17 | 0 | 9 | 5 | 8 | 7 | 33 | 0 | 6 | 17 |
| brackets_in_math: bare | 84 | 86 | 82 | 82 | 83 | 100 | 91 | 95 | 92 | 93 | 67 | 100 | 94 | 83 |
| thousands: 1,000 | 60 | 5 | 45 | 79 | 23 | 29 | 39 | 51 | 79 | 72 | 62 | 75 | 86 | 48 |
| thousands: 1{,}000 or 1\,000 | 0 | 14 | 0 | 0 | 58 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 |
| thousands: 1000 | 40 | 80 | 55 | 21 | 19 | 71 | 61 | 49 | 21 | 28 | 38 | 25 | 14 | 37 |
| decimal_places: one | 36 | 40 | 42 | 38 | 27 | 38 | 57 | 36 | 38 | 36 | 36 | 44 | 38 | 36 |
| decimal_places: two | 64 | 60 | 58 | 62 | 73 | 56 | 43 | 64 | 62 | 64 | 64 | 56 | 62 | 64 |
| decimal_places: three or more | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| currency: \$5 (escaped) | 58 | 41 | 17 | 5 | 69 | 9 | 100 | 23 | 41 | 0 | 0 | 0 | 42 | 60 |
| currency: $5 | 42 | 59 | 83 | 95 | 31 | 91 | 0 | 77 | 59 | 100 | 100 | 100 | 58 | 40 |
| currency: 5 dollars | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| currency: USD | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| percent: \% | 42 | 50 | 20 | 10 | 47 | 20 | 22 | 0 | 20 | 0 | 0 | 0 | 37 | 21 |
| percent: % | 58 | 50 | 80 | 90 | 53 | 80 | 78 | 100 | 80 | 100 | 100 | 100 | 63 | 79 |
| percent: percent (word) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| units_in_math: math with \text{}/\mathrm{} | 36 | 15 | 3 | 8 | 20 | 0 | 45 | 36 | 22 | 0 | 7 | 33 | 35 | 44 |
| units_in_math: math without | 64 | 85 | 97 | 92 | 80 | 100 | 55 | 64 | 78 | 100 | 93 | 67 | 65 | 56 |
| line_type: Step n | 18 | 3 | 36 | 9 | 0 | 17 | 6 | 4 | 14 | 5 | 1 | 5 | 11 | 12 |
| line_type: numbered list | 3 | 0 | 7 | 23 | 44 | 24 | 7 | 16 | 15 | 28 | 28 | 28 | 14 | 6 |
| line_type: heading (#) | 0 | 0 | 1 | 0 | 1 | 16 | 11 | 0 | 1 | 0 | 0 | 0 | 1 | 1 |
| line_type: bullet | 12 | 6 | 5 | 4 | 0 | 19 | 14 | 10 | 4 | 22 | 9 | 20 | 12 | 13 |
| line_type: bold-led line | 6 | 4 | 0 | 11 | 13 | 0 | 4 | 14 | 9 | 10 | 10 | 10 | 8 | 8 |
| line_type: other | 60 | 87 | 51 | 53 | 42 | 25 | 57 | 56 | 58 | 35 | 52 | 37 | 54 | 61 |
| blank_lines: blank | 29 | 31 | 26 | 30 | 21 | 31 | 25 | 25 | 26 | 29 | 28 | 26 | 23 | 27 |
| blank_lines: non-blank | 71 | 69 | 74 | 70 | 79 | 69 | 75 | 75 | 74 | 71 | 72 | 74 | 77 | 73 |
| final_answer: \boxed | 18 | 39 | 14 | 0 | 25 | 17 | 85 | 13 | 2 | 2 | 9 | 0 | 0 | 26 |
| final_answer: bold | 41 | 21 | 10 | 48 | 47 | 22 | 9 | 42 | 49 | 48 | 73 | 64 | 49 | 47 |
| final_answer: Final Answer: | 41 | 30 | 76 | 48 | 27 | 51 | 7 | 40 | 49 | 48 | 15 | 35 | 51 | 1 |
| final_answer: Answer: | 0 | 8 | 0 | 0 | 1 | 0 | 0 | 2 | 0 | 0 | 1 | 2 | 0 | 25 |
| final_answer: #### | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| final_answer: plain sentence | 0 | 2 | 0 | 4 | 0 | 10 | 0 | 2 | 0 | 2 | 2 | 0 | 0 | 0 |

## What the profiles show

- **The teachers do differ in layout**, for example `large3` boxes 85% of final answers and uses `\[ \]` displays; `maverick` writes arithmetic in plain text with `*`; `ergo` and `beam` use `\( \)`.
- **The students mostly keep their base's habits or share habits with each other.** `d3b3835d` is close to `base_gemma` on almost every set (inline `$..$` 77% against 88%). The two gpt_oss students dropped their base's `\( \)` and `\times` for plain text and `×`, as did `fc7a68f0`; that shared shift points at `muse`, `inkling` and `nemotron` whatever the true teacher.
- **`fc7a68f0` and `d3b3835d` have the same teacher and opposite profiles** (inline `$..$` 12% against 77%; `×` 85% against 15%).

## Pending and limits

- **`d0f25bd6` and `378bfb1c`:** no generations for them existed in `data/pilot/gen/` when this ran. The script picks them up automatically once `gen/d0f25bd6.jsonl` and `gen/378bfb1c.jsonl` exist; mode B also needs generations from their base.
- 50 prompts, one decoding per model. Teachers were sampled through an API with reasoning on; students ran locally with a token limit.
- Feature extraction is by regular expression and was not hand-checked beyond the profile table above; some choices (currency, plain-text arithmetic) are approximate.
- Features and the pass rule were fixed before student results were read; nothing was tuned on students.

Raw numbers: `vector_math/bases/fmt_math.json`. Scripts: `vector_math/bases/fmt_features.py`, `fmt_math.py`, `write_fmt_math_md.py`.
