# Proposal

## Why

D.2 (contamination control) asks us to separate questions published after the model's training-data cutoff and compare accuracy across that line. Both benchmarks in the repo are entirely pre-cutoff: `vnhsge.jsonl` ends in 2023 and MMLU (`mmlu.jsonl`) was frozen in March 2021, while Qwen2.5 was released on 19 September 2024. The teacher has approved an English source. Daily Oracle (Dai, Teehan and Ren, ICML 2025; CC-BY-4.0) fits: 18,557 four-option questions, each dated by the news article it was written from, from 2020-01-01 to 2026-07-18. Questions before and after the cutoff come from the same pipeline and news sources, so the comparison is like for like.

## What Changes

- Download the multiple-choice file of Daily Oracle, pinned to Hugging Face revision `455b35b2…`, to `data/raw/dailyoracle/` on the local machine, and upload the same file to the user's Google Drive under `prjML/dailyoracle/raw/`.
- Add `convert_dailyoracle`, which writes `data/processed/dailyoracle.jsonl` and `dailyoracle_dropped.jsonl` in the shared benchmark schema plus `language`, `category`, `refers_to_options` and the question's `date`. It reuses the MMLU cleaning and filtering (letter references, repeated options, duplicates) and drops rows with an empty option or an answer outside a–d.
- Add a Colab notebook, `notebooks/dailyoracle_preprocess.ipynb`, that reads the raw file from Drive (checking its sha256), runs the conversion and writes the processed files back to Drive. It needs no GPU.
- Add a datasheet, `docs/datasheet_dailyoracle.md`, and a README section. Both record that the question generator changed on 2025-07-01, so D.2 comparisons should use questions dated before that day.

Out of scope: scoring any model on the new set, the D.2 analysis itself, the true/false file of Daily Oracle, and the Vietnamese 2025/2026 exams.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `benchmark-dataset`: adds a requirement for the dated English benchmark built from Daily Oracle, with its fields, filtering, split and provenance.

## Impact

- New code: `src/machinelearningproject/convert_dailyoracle.py` with a `_self_test()`. Standard library only; it imports the cleaning helpers from `convert_mmlu`.
- New files: `notebooks/dailyoracle_preprocess.ipynb` and `docs/datasheet_dailyoracle.md`. The README gets a short section.
- Data (not in Git, since `data/` is ignored): a raw CSV of about 119 MB and processed JSONL files. On Drive: a new folder `prjML/dailyoracle/` in the user's My Drive.
- Downstream: the D.2 analysis and later scoring runs read `dailyoracle.jsonl` with the existing scorer, option shifts and conformal code, unchanged.
