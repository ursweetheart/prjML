# Design

## Context

- **Source file, checked on 2026-11-30.** `mc_questions_2020-01-01_2026-07-18.csv` from `agentic-learning-ai-lab/daily-oracle`, revision `455b35b2a2415034b05ef91e56c80191fef4a737`, 119,302,323 bytes, sha256 `c8c0b5adaa266fa5e9c1ec59b9cd7d9182c89607d39eb0ef2b269cbb12e58178`.
  - 18,557 rows. Answers are lower-case `a`–`d` and close to uniform.
  - Dates run from 2020-01-01 to 2026-07-18. There are 4,748 rows from 2024-09-20 on and 2,072 from 2025-07-01 on.
  - Problem rows: one row has an empty choice and two have choices that refer to other choices. There are no duplicate questions and no repeated options.
  - The CSV holds whole articles (`text`), so the field size limit has to be raised.
- **Generator switch.** The dataset card says the questions were generated with gpt-5.2 and gpt-5-mini from 2025-07-01. Before that day another generator was used.
- **Existing code.** `convert_mmlu.py` already has `clean`, `names_letters`, `refers_to_options`, `dedup_key`, `validate`, `write_jsonl` and `sha256`. `scorer.record_prompt` already handles `language: en`. `notebooks/mmlu_scorer.ipynb` embeds the `src/` package as a base64 zip and writes results to `MyDrive/prjML/`.
- **Google Drive, checked on 2026-11-30 (the user's My Drive).** There is no `prjML` folder: the MMLU notebook ran in Tùng's account, and its outputs are not in this Drive. What exists from the project:
  - `vnhsge.jsonl` in the root (14,417,584 bytes, 26/11, the same size as the local file).
  - `Ai_Scorer_A.ipynb` in the root.
  - `Colab Notebooks/Ai_Scorer.ipynb` (26/11).
  - `cache_qwen05b/`, holding `meta.json`, `shift0..3.npy` and `quant_error_int{4,8}_{sym,asym}.csv`.
  - `docs_prj_ml`, an empty Google Doc.
  - Nothing for MMLU or Daily Oracle.

## Goals / Non-Goals

**Goals:**
- The same raw bytes on the local machine, on Drive and on Colab, checked by sha256.
- A Colab run that needs only the Drive file and a CPU runtime, and writes its outputs back to Drive.
- A local run that gives byte-identical output.

**Non-Goals:**
- Reorganising the existing Drive files (moving `vnhsge.jsonl` or `cache_qwen05b/` into `prjML/`).
- Keeping the article text in the processed file.

## Decisions

- **Reuse the MMLU helpers by import, not a shared module.** `convert_dailyoracle` imports the helpers from `convert_mmlu`. Moving them into a common module would touch a file that another member owns and that is already tested, for no gain in behaviour.
- **Keep every date; do not cut at the generator switch.** Rows from 2025-07-01 on stay in the file, and `date` is a field. The conversion prints the three date bands, and the datasheet says D.2 should compare questions dated before 2025-07-01.
  - Alternative: drop the later rows. That would lose questions that are needed for newer models and fix one model's cutoff into the data.
- **`id` is `dailyoracle:<row>`**, where row is the 0-based data row of the pinned CSV. It is stable because the file is pinned by revision and sha256. Alternative: hash the question text. That is longer and gives no benefit for a pinned file.
- **`subject` = `category` = the Daily Oracle category.** The prompt then reads "…questions (with answers) about Economics & Business." The MMLU analysis cell, which reads `category`, also works unchanged.
- **`source_url` is the article URL.** It gives provenance per question, which matters for checking dates. `year` is the year of `date`, as a string, as in the other files.
- **Split by (category, year-month).** Every month is then half calibration and half test, so conformal prediction and D.2 can both use either split without one month falling entirely in one half.
- **Drive layout.** New folders `My Drive/prjML/dailyoracle/raw/` (the CSV as downloaded) and `My Drive/prjML/dailyoracle/` (the notebook's outputs). The folder name matches the MMLU notebook's `prjML`, so later notebooks share one folder.
- **Notebook.** `notebooks/dailyoracle_preprocess.ipynb` runs these steps:
  1. Mount Drive.
  2. Write the embedded `src/` snapshot, as the MMLU notebook does.
  3. Copy the raw CSV from Drive and check its sha256. If the file is missing on Drive, download the pinned revision from Hugging Face.
  4. Run `python -m machinelearningproject.convert_dailyoracle`.
  5. Print a check table: rows per year, date bands, a sample prompt per band.
  6. Copy `dailyoracle.jsonl` and `dailyoracle_dropped.jsonl` to Drive.

  Alternative: `git clone` the repo in Colab. The repo may be private, and the snapshot pattern already works.

## Risks / Trade-offs

- [The Drive connector may refuse a 119 MB upload] → Upload `mc_questions_….csv.gz` (35.8 MB, `gzip -9`) instead. The notebook then gunzips it before checking the sha256 of the CSV. The sha256 always refers to the uncompressed file.
- [The questions are LLM-generated from news, not exam items, and post-cutoff questions ask about events a model could not know] → Accuracy after the cutoff measures how well a model guesses or predicts, not only contamination. The datasheet says so, and D.2 reads the drop as an upper bound on memorisation.
- [Later questions are generated differently (generator switch)] → Use the date bands. D.2 compares 2024-09-19 to 2025-06-30 against an equally long window before the cutoff.
- [Hugging Face updates the file daily] → The download is pinned to revision `455b35b2…`, and the conversion prints the sha256.
- [The embedded snapshot can drift from `src/`] → Rebuild the snapshot in the same commit that changes the converter, and check that the files are identical, as was done for the MMLU notebook.

## Migration Plan

This change only adds files and changes no existing outputs. To undo it, delete `prjML/dailyoracle/` on Drive and the new files in the repo.
