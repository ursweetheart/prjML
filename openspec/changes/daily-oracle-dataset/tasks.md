# Tasks

## 1. Raw data on the machine and on Drive

- [x] 1.1 Download `mc_questions_2020-01-01_2026-07-18.csv` at revision `455b35b2a2415034b05ef91e56c80191fef4a737` to `data/raw/dailyoracle/`; verify `sha256sum` prints `c8c0b5adaa266fa5e9c1ec59b9cd7d9182c89607d39eb0ef2b269cbb12e58178`
- [x] 1.2 Create the Drive folders `My Drive/prjML/dailyoracle/raw/` and put the raw CSV there. The connector caps uploads at 10 MB (CSV 119 MB, gzip 35.8 MB, xz 16 MB), so per the user's choice the notebook places it: on its first Colab run it downloads the pinned revision, checks the sha256 and saves a copy to `raw/` (see `notes.md`). Verified: folders exist on Drive, and the save-to-Drive path ran locally against a scratch Drive folder

## 2. Converter

- [x] 2.1 Create `src/machinelearningproject/convert_dailyoracle.py` (standard library plus the helpers imported from `convert_mmlu`). It reads the pinned CSV with a raised field size limit, builds records as in the spec (id, upper-case answer, trimmed and cleaned text, `date`, `year`, `category`, `refers_to_options`, article `source_url`), drops and logs rows by reason, dedups, and splits by (category, year-month) with seed 0. Verify that the file parses
- [x] 2.2 Add `_self_test()` covering the spec scenarios: a valid row converts to `dailyoracle:41`, `C`, `2024`; trailing spaces are trimmed; an empty choice is dropped as `empty`; `Both A and B` is dropped as `letter reference`; `All of the above` is kept and flagged; a duplicate is dropped; a 31-record group splits 15/16; two builds are identical. `main()` runs it first. Verify with `uv run python -c "from machinelearningproject.convert_dailyoracle import _self_test; _self_test()"`
- [x] 2.3 Add validation (answer, empty fields, duplicate ids, split, ISO date) before writing, the missing-file error with the download command, and the summary print (sha256, per year, per reason, split sizes, the three date bands). Verify by running `uv run python -m machinelearningproject.convert_dailyoracle` locally: about 18,554 kept, 3 dropped, and the band counts match the CSV check (rows from 2025-07-01 on: 2,072 minus any dropped)
- [x] 2.4 Verify reproducibility: run the conversion twice and check with `cmp` that both `dailyoracle.jsonl` files are identical. Verify that `scorer.record_prompt` builds an English prompt for one record from each date band

## 3. Colab notebook

- [x] 3.1 Create `notebooks/dailyoracle_preprocess.ipynb` with these cells:
  - mount Drive;
  - embed the current `src/` and `pyproject.toml` as a base64 zip (as in `mmlu_scorer.ipynb`);
  - copy the raw file from `MyDrive/prjML/dailyoracle/raw/`, gunzipping it if it is `.gz`, check its sha256, and fall back to the pinned Hugging Face URL if it is missing;
  - run the converter;
  - print a check table with rows per year, date bands and one sample prompt per band;
  - copy both JSONL files to `MyDrive/prjML/dailyoracle/`.

  Verify that the notebook parses as JSON and that the embedded snapshot is byte-identical to `src/`
- [x] 3.2 Run the notebook's cells locally in order, with the Drive paths pointed at a scratch folder, and verify that the output `dailyoracle.jsonl` is byte-identical to the one from task 2.3
- [x] 3.3 Upload the notebook to Drive (`My Drive/prjML/`) so it opens in Colab; verify it is listed on Drive

## 4. Documentation

- [x] 4.1 Write `docs/datasheet_dailyoracle.md` in the style of `docs/datasheet_mmlu.md`. It covers the source and revision, CC-BY-4.0, the counts, the filtering, the split, the generator switch on 2025-07-01, the advice to compare 2024-09-19 to 2025-06-30 against a pre-cutoff window of the same length, and the caveat that post-cutoff accuracy also measures prediction. Verify that every number in it matches the output of task 2.3
- [x] 4.2 Add a README section with the download command, the local run command, the Colab notebook and the Drive layout; verify that the commands run as written
- [x] 4.3 Update the D.2 row of `docs/requirements-matrix.md`, which currently says "Chưa có: chưa thu đề 2025", to name `dailyoracle.jsonl` as the post-cutoff set; verify the row mentions it

## Workflow follow-up

- Run the notebook on Colab once and check that its printed sha256 and counts match the local run.
- Archive the change after review.
