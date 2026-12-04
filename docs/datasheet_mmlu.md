# Datasheet: English benchmark (MMLU test set)

Following Gebru et al. (2021), "Datasheets for datasets". Companion to the VNHSGE datasheet.

## Motivation
- **Purpose.** An English counterpart to the Vietnamese VNHSGE benchmark, so that the same models, scorer, conformal and quantization code can be compared across the two languages (Topic 12, D.3–D.5).
- **Creators of the source.** Hendrycks, Burns, Basart, Zou, Mazeika, Song and Steinhardt, "Measuring Massive Multitask Language Understanding", ICLR 2021. Our file is a derived version built by Group 4 (QT02).

## Composition
- **Instances.** 13,826 four-option multiple-choice questions in 57 subjects, from the 14,042-question MMLU test set. Categories: humanities 4,662, STEM 3,101, social sciences 3,042, other 3,021.
- **Fields.** The VNHSGE schema (`id`, `subject`, `year`, `exam`, `exam_type`, `level`, `question`, `option_a`–`option_d`, `answer`, `source_url`, `retrieved_at`, `split`, `variant_of`) plus `language`, `category`, `refers_to_options`. `level` and `variant_of` are null.
- **Labels.** `answer` is the key given by MMLU. Answers: A 3,184, B 3,414, C 3,534, D 3,694.
- **Splits.** Calibration 6,901 and test 6,925, half of each subject (seed 0). 46 (college physics) to 767 (professional law) test questions per subject.
- **Personal data.** None.

## Collection and preprocessing
- **Source.** `https://people.eecs.berkeley.edu/~hendrycks/data.tar` (the authors' archive), sha256 `bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b`, downloaded 27 November 2026 (UTC). Only `data/test/*.csv` is used; `dev`, `val` and `auxiliary_train` are not.
- **Steps** (`src/machinelearningproject/convert_mmlu.py`, standard library only):
  1. NFC normalisation, every line break as `\n`, trailing spaces removed.
  2. Dropped, 97: an option names other options by letter ("Both A and B"); a cyclic option shift would change its meaning.
  3. Kept but flagged, 558: an option such as "All of the above" refers to the other options as a whole (`refers_to_options`).
  4. Dropped, 14: two options identical ignoring case (source errors).
  5. Dropped, 105: duplicate stem and options; the first copy in subject-name order is kept.
  Every dropped item is listed with its reason in `data/processed/mmlu_dropped.jsonl`.
- **Checks.** The regular expressions were checked against every match in the test set; two false positives (`a,b in H`, `C, C++`) were fixed and are in the self-test.

## Uses
- **Intended.** Zero-shot scoring by answer-letter log-probability, option-shift position bias, split conformal prediction, quantization and model comparison.
- **Contamination.** MMLU was published in 2020 and is widely used; it is very likely in the training data of current models. It belongs to the pre-cutoff side of the D.2 check and must not be read as a clean test of knowledge.
- **Not intended.** Claims about Vietnamese ability; comparison with published MMLU numbers without noting our filtering (13,826 of 14,042 questions, zero-shot, cyclic shifts).

## Distribution and licence
MMLU is released under the MIT licence. The raw archive and derived files are kept out of Git (`data/` is ignored); the repository holds the download command and the conversion script, which rebuild the file exactly.

**Access.** The data came from one download of `https://people.eecs.berkeley.edu/~hendrycks/data.tar` (its sha256 is printed by the converter); no crawling. The host's robots.txt (read 2026-12-03) does not disallow `/~hendrycks/` and sets `Crawl-delay: 10`, which a single request does not reach.

## Maintenance
Group 4. Changing a preprocessing rule changes the item set: record it here and in `openspec/specs/benchmark-dataset/spec.md`.
