# Datasheet: Vietnamese exam benchmark (VNHSGE, multiple choice)

Following Gebru et al. (2021), "Datasheets for datasets". Companion to the MMLU and Daily Oracle datasheets.

## Motivation
- **Purpose.** The main benchmark of Topic 12 (D.1–D.5). It holds multiple-choice questions from the Vietnamese national high-school graduation exam (THPT), which the models are scored on for accuracy, conformal coverage, quantization and the abstention rule.
- **Creators of the source.** Dao et al., "VNHSGE: VietNamese High School Graduation Examination Dataset for Large Language Models", arXiv 2305.12199 (2023), repository `github.com/Xdao85/VNHSGE`. Our file is a derived version built by Group 4 (QT02).

## Composition
- **Instances.** 15,827 four-option questions in eight subjects:

  | Subject | English | Mathematics | History | Chemistry | Civic Education | Biology | Physics | Geography |
  |---|---|---|---|---|---|---|---|---|
  | Questions | 2,491 | 2,030 | 1,971 | 1,945 | 1,879 | 1,845 | 1,842 | 1,824 |

- **Exam type** (`exam_type`, from the source file name):
  - `official`, 1,396: real exam papers, 2019–2023 (2019: 138, 2020: 259, 2021: 270, 2022: 688, 2023: 41).
  - `illustrative`, 1,593: the Ministry's sample papers, 2019–2023 (314–324 a year).
  - `practice`, 12,838: practice papers collected by the source authors. Their year is unknown and is written `unknown (≤2023)`.
- **Fields.** `id` (`vnhsge:<source ID>`), `subject`, `year`, `exam`, `exam_type`, `level`, `question`, `option_a`–`option_d`, `answer`, `source_url` (the source file at the pinned commit), `retrieved_at`, `split`, `variant_of`. `level` and `variant_of` are null in this file.
- **Labels.** `answer` is the source key: A 4,055, B 4,022, C 4,002, D 3,748.
- **Difficulty (D.1).** The source has no difficulty label. `results/vnhsge_difficulty.csv` gives an empirical level for every question: the share of 12 scorings that are right (Qwen2.5-0.5B, 1.5B and 3B, four option orders each). Easy (≥ 0.75) 3,693, medium 6,586, hard (≤ 0.25) 5,548. It measures difficulty for these three models only.
- **Splits.** Calibration 7,909 and test 7,918. Within each (subject, exam type) group the records are shuffled with seed 0 and the first half, rounded down, goes to calibration. The two halves are therefore exchangeable, which split conformal prediction needs.
- **Personal data.** None. Civic Education questions use invented names ("anh A", "chị B").

## Collection and preprocessing
- **Source.** The JSON files in `Dataset/VNHSGE-V/JSON format/`, pinned to commit `04c845dccd5bf7b619e1e6b3ddae4d53c1264620` (commit date 2026-10-30, written to `retrieved_at`).
- **Steps** (`src/machinelearningproject/convert_vnhsge.py`, standard library only):
  1. Dropped, 30: Literature. Its questions are essays, not multiple choice.
  2. Dropped, 888: questions with a figure (`Image_Question` or `\includegraphics`), which a text-only model cannot see.
  3. Dropped, 13: the answer key is not one of A–D.
  4. Dropped, 69: the four options cannot be parsed. The question text holds stem and options together, and `parse_options` uses the last `A.` that is followed by `B.`, `C.` and `D.` in order. The self-test has 20 real failure cases.
  5. NFC normalisation, and the leading question number ("Câu 12:", "Question 6") removed from the stem.
  6. Dropped, 227: duplicates. The match uses the whitespace-normalised stem and options. Official papers are kept first, then illustrative, then practice.

  Every dropped item is listed with its reason in `data/processed/vnhsge_dropped.jsonl` (1,227 rows).
- **Checks.** 30 random records were compared by hand with the source files, and all 30 matched (20 November 2026). The output is byte-identical on every run for the same commit (sha256 `e9faba66b80940632c07cd376c05ebf5609c1d863baf5f0299796d91183644e3`), and the Colab notebooks verify this hash before scoring.

## Uses
- **Intended.** Zero-shot scoring by answer-letter log-probability with four cyclic option shifts (A.1), split conformal prediction and APS (A.2), the quantization comparison (D.4), and the analysis by subject and question type (D.5).
- **Contamination.** Every question is from 2023 or earlier, before Qwen2.5 (released 19 September 2024), and the repository has been public since 2023. Accuracy here may include memorisation. D.2 checks this with option permutations and paraphrased stems, and uses the dated Daily Oracle set for the before/after-cutoff comparison.
- **Not intended.**
  - Claims about the real exam, because 81% of the questions are practice items of unknown origin.
  - Mathematics and Physics questions keep their LaTeX source (`$...$`, sometimes without `$`). A model reads it as text, not as rendered formulas.

## Distribution and licence
The VNHSGE repository has no licence file, and the paper describes the data as released for research. We therefore do not redistribute the data. `data/` is git-ignored, and the repository holds the clone command and the conversion script, which rebuild the file exactly (see `README.md`).

**Access.** The data came from one shallow `git clone --depth 1 https://github.com/Xdao85/VNHSGE.git` (commit `04c845d`), over Git's HTTP protocol. No web pages were scraped. GitHub's robots.txt (read 2026-12-03) is written for web crawlers and lists web paths such as `/*/raw/` and `/*/tree/`; a clone does not request those pages.

## Maintenance
Group 4. Changing a preprocessing rule changes the item set and the hash checked by the notebooks. Record the change here and in `openspec/specs/benchmark-dataset/spec.md`.
