# Spec Delta

## ADDED Requirements

### Requirement: Dated English benchmark from Daily Oracle
`convert_dailyoracle` SHALL write the Daily Oracle multiple-choice file (`data/raw/dailyoracle/mc_questions_2020-01-01_2026-07-18.csv`) to `data/processed/dailyoracle.jsonl` in the shared record schema, plus `language` (`en`), `category`, `refers_to_options` and `date`. Text SHALL be NFC with every line break written as `\n`.

#### Scenario: A valid row is converted
- **WHEN** CSV data row 41 has a question, four non-empty choices, answer `c`, date `2024-10-03` and category `Sports`
- **THEN** the record has `id` `dailyoracle:41`, `answer` `C`, `date` `2024-10-03`, `year` `2024`, `subject` and `category` `Sports`, `exam` `Daily Oracle MC`, `exam_type` `benchmark`, and `level` and `variant_of` null

#### Scenario: Choices are trimmed
- **WHEN** a choice ends with spaces or a line break, as in `The DC Preservation League and Democracy Forward.  `
- **THEN** the option is stored without them

### Requirement: Daily Oracle rows that break the format are dropped
The conversion SHALL drop a row when its answer is not one of a–d in any case, when its question or any choice is empty, when two choices are equal ignoring case, when a choice names other choices by letter, or when an earlier kept row has the same question and choices ignoring case and whitespace. Each dropped row SHALL be logged in `data/processed/dailyoracle_dropped.jsonl` with its row number, date and reason (`answer`, `empty`, `repeated option`, `letter reference`, `duplicate`).

#### Scenario: Empty choice
- **WHEN** a row's `choice_b` is empty
- **THEN** it is absent from the benchmark and logged with reason `empty`

#### Scenario: Choice that names other choices
- **WHEN** a choice is `Both A and B`
- **THEN** the row is dropped with reason `letter reference`

#### Scenario: All of the above
- **WHEN** a choice is `All of the above`
- **THEN** the row is kept with `refers_to_options` true

### Requirement: Daily Oracle split is stratified by category and month
Within each (category, year-month of `date`) group, half of the records (rounded down) SHALL be `calibration` and the rest `test`, by a shuffle with seed 0 after sorting by `id`. A rerun on the same file SHALL write byte-identical output.

#### Scenario: Group sizes
- **WHEN** the (Sports, 2025-03) group has 31 records
- **THEN** 15 are `calibration` and 16 are `test`

#### Scenario: Rerun
- **WHEN** the conversion runs twice on the same CSV
- **THEN** both runs write identical `dailyoracle.jsonl` files

### Requirement: Daily Oracle provenance is recorded
`source_url` SHALL be the article URL of the row and `retrieved_at` the date of the pinned Hugging Face revision (2026-07-19), so the output does not depend on when or where the file was downloaded. On success the conversion SHALL print the raw file's sha256, kept counts per year, dropped counts per reason, the split sizes, and the number of records dated before 2024-09-19, from 2024-09-19 to 2025-06-30, and from 2025-07-01 (the day the question generator changed).

#### Scenario: Summary
- **WHEN** the conversion finishes
- **THEN** it prints the sha256, the per-year and per-reason counts, the split sizes and the three date-band counts

#### Scenario: Missing raw file
- **WHEN** the raw CSV is not in `data/raw/dailyoracle/`
- **THEN** the conversion exits with an error that gives the download command, and writes nothing

### Requirement: Invalid Daily Oracle output stops the conversion
The conversion SHALL exit with an error, before replacing an existing `dailyoracle.jsonl`, if any record has an `answer` outside A–D, an empty question or option, a duplicate id, a missing split, or a `date` that is not an ISO date.

#### Scenario: Broken output
- **WHEN** a code change makes a record's `option_d` empty
- **THEN** the conversion exits with a non-zero status naming the record, and the previous `dailyoracle.jsonl` is unchanged
