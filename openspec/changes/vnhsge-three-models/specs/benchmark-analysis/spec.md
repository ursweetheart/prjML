# Spec Delta

## Purpose

Turns per-question results of several models on one benchmark into the Part D findings: a paired significance test between two models, an empirical difficulty level per question, simple question-type tags, and a selective-answering rule that declines when the conformal prediction set is too large.

## ADDED Requirements

### Requirement: Paired McNemar test
Given, for the same questions, whether model A and model B answered each one correctly, the module SHALL return `n10` (A right, B wrong), `n01` (A wrong, B right) and the two-sided p-value of the exact binomial test of `n10` successes in `n10 + n01` trials with probability 1/2. When `n10 + n01 = 0` the p-value SHALL be 1. The inputs SHALL have the same length, and a length mismatch SHALL raise an error.

#### Scenario: All disagreements one way
- **WHEN** A is wrong and B is right on 6 questions, and they agree on every other question
- **THEN** `n10 = 0`, `n01 = 6` and the p-value is `0.03125`

#### Scenario: Balanced disagreements
- **WHEN** `n10 = 5` and `n01 = 5`
- **THEN** the p-value is 1

#### Scenario: Agrees with the MMLU three-model run
- **WHEN** `n10 = 1149` and `n01 = 2816`
- **THEN** the p-value is `4.47e-159` to three significant figures, as printed in `results/mmlu_report_3models.txt` for 0.5B vs 1.5B

#### Scenario: No disagreement
- **WHEN** both models are right on exactly the same questions
- **THEN** `n10 = n01 = 0` and the p-value is 1

### Requirement: Empirical difficulty level
Given an `(N, R)` boolean array of correct or incorrect outcomes per question (for example 3 models by 4 option shifts, so R = 12), the module SHALL return each question's share of correct outcomes and a level: `easy` when the share is at least 0.75, `hard` when it is at most 0.25, and `medium` otherwise.

#### Scenario: Level boundaries with 12 outcomes
- **WHEN** three questions have 9, 6 and 3 correct outcomes out of 12
- **THEN** their shares are `0.75`, `0.5` and `0.25` and their levels are `easy`, `medium` and `hard`

### Requirement: Question-type tags
For a benchmark record, the module SHALL return two boolean tags. `formula` SHALL be true when the question or any option contains a `$` (LaTeX math). `negated` SHALL be true when the question stem asks for the false or excluded option, in Vietnamese phrasing (for example "không đúng", "là sai", "sai?", "ngoại trừ", upper-case "KHÔNG") or English phrasing (upper-case "NOT", "EXCEPT", or "incorrect"). A lower-case "không" used as an ordinary word SHALL NOT set `negated`.

#### Scenario: Negated Vietnamese stem
- **WHEN** the question is "Phát biểu nào sau đây không đúng về amino axit?"
- **THEN** `negated` is true

#### Scenario: Ordinary "không"
- **WHEN** the question is "Ở cừu, kiểu gen aa quy định không sừng. Phát biểu nào sau đây đúng?"
- **THEN** `negated` is false

#### Scenario: Formula
- **WHEN** an option is `$x^2 + 1$` and the question has no `$`
- **THEN** `formula` is true

### Requirement: Selective answering by prediction-set size
Given option probabilities, conformal prediction sets and a maximum set size `k`, the module SHALL answer a question with its highest-probability option only when its set has between 1 and `k` options, and SHALL decline otherwise. It SHALL report the answer rate and the accuracy on answered questions, which is NaN when nothing is answered.

#### Scenario: Worked example
- **WHEN** four questions have set sizes 1, 1, 2 and 0, `k = 1`, and the top option is correct for the first question only
- **THEN** two questions are answered, the answer rate is `0.5`, and the accuracy on answered questions is `0.5`

#### Scenario: Larger k answers more
- **WHEN** the same four questions are evaluated with `k = 2`
- **THEN** three questions are answered and the question with the empty set is still declined

#### Scenario: Nothing answered
- **WHEN** every set is empty or larger than `k`
- **THEN** the answer rate is 0 and the accuracy on answered questions is NaN, with no error

### Requirement: Confidence baseline for selective answering
Alongside the set-size rule, the module SHALL report a baseline: the accuracy on the same number of questions, chosen as those with the largest maximum option probability.

#### Scenario: Baseline at the same answer rate
- **WHEN** the set-size rule answers `m` questions
- **THEN** the baseline accuracy is computed on the `m` questions with the largest maximum option probability
