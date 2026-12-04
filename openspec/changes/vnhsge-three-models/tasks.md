# Tasks

## 1. Analysis module

- [x] 1.1 Add `src/machinelearningproject/analysis.py` with the four behaviours in `specs/benchmark-analysis/spec.md`:
  - McNemar via `scipy.stats.binomtest`, p = 1 when there are no disagreements, error on a length mismatch;
  - difficulty share and level;
  - `formula` and `negated` tags with the patterns measured in design.md;
  - selective answering with the max-probability baseline and NaN when nothing is answered.

  Add `_self_test()` covering every spec scenario, and run it with `python -m`. Verify `uv run python -m machinelearningproject.analysis` prints a pass line (seconds on CPU)
- [x] 1.2 Run the tags over the local `data/processed/vnhsge.jsonl` in one short `uv run python -c`. Verify the counts equal design.md (`negated` 489, `formula` 5,416)

## 2. Colab notebook

- [x] 2.1 Create `notebooks/vnhsge_three_models.ipynb` from `notebooks/vnhsge_scorer.ipynb`:
  - markdown header: purpose, T4 runtime, about 75 min, keep the tab active, outputs;
  - setup cell with the same `VN_*` overrides;
  - a fresh embedded snapshot of `src/` and `pyproject.toml`, now including `analysis.py`;
  - the same data cell with the sha256 check;
  - scoring loop over `MODELS` (0.5B, 1.5B, 3B) with cache skip, fp16, `batch_size=16`, `max_tokens=8192`; it saves `seconds`, `device` and peak GPU memory in each `.npz`, and stops on CPU only when a cache is missing;
  - report cell: per model, accuracy ± CI overall, per shift, per subject and per exam type; McNemar for the three pairs; plain and APS conformal at alpha 0.1/0.05 on the official split; five re-splits (seeds 0–4) as mean (SD); coverage and size per subject at both alphas; D.5 set size per subject, per exam type and per tag; the fixed rule (alpha 0.1, k = 1) with its baseline, plus the sensitivity grid; D.1 difficulty counts overall and per subject;
  - the report goes to `vnhsge_report_3models.txt` and the difficulty to `vnhsge_difficulty.csv` in `My Drive/prjML/vnhsge/`.

  Verify the notebook parses as JSON and its embedded snapshot is byte-identical to `src/` and `pyproject.toml`
- [x] 2.2 Smoke-test locally without loading a model (design decision 8):
  - in a scratch Drive folder, write three `_limit300` caches: the real 0.5B scores for the first 300 records, and two seeded noisy copies named for 1.5B and 3B;
  - run the notebook with `VN_LIMIT=300`.

  Verify that every model prints the cache-hit line, the report contains each section listed in 2.1, the 0.5B accuracy line equals the one computed directly from the cache, and the outputs carry the `_limit300` suffix
- [x] 2.3 Upload the notebook to `My Drive/prjML/`. Verify it is listed on Drive next to `vnhsge/`, which holds the existing 0.5B cache

## 3. Colab run (user)

- [x] 3.1 The user opens `My Drive/prjML/vnhsge_three_models.ipynb` in VS Code, selects the Colab kernel on a T4 runtime, and runs all cells. Verify that `My Drive/prjML/vnhsge/` holds the 1.5B and 3B caches, `vnhsge_report_3models.txt` and `vnhsge_difficulty.csv`, all without a `_limit` suffix, and that the report header shows 15,827 records and a CUDA device

## 4. Record results

- [x] 4.1 Read the report and the difficulty file from Drive. Save them as `results/vnhsge_report_3models.txt` and `results/vnhsge_difficulty.csv`, and write `results/vnhsge_3models.md` in the layout of `results/mmlu_3models.md`, with D.3, D.5 and D.1 sections and a short "Reading" section that states the difficulty caveat and the one-family caveat. Verify:
  - every number in the `.md` appears in the raw report;
  - the 0.5B rows equal `results/vnhsge_qwen2.5-0.5b.md` (accuracy 0.4076, coverage 0.9009 at alpha 0.1 plain);
  - the CSV has 15,827 rows plus a header.
- [x] 4.2 Update `docs/planning/requirements-matrix.md`:
  - rows D.1 (difficulty tag now in `results/vnhsge_difficulty.csv`), D.3 and D.5, with headline figures and the evidence file;
  - shared-requirement rows: "≥ 1 Part A implementation used in D" (scorer and conformal), and "mean ± SD over ≥ 5 runs" (the five re-splits);
  - the "Cập nhật ngày" line.

  Verify each edited row has the same column count as its table header

## Workflow follow-up

- Commit the module, notebook and results when the user asks.
- Archive the change after review, syncing `benchmark-analysis` into `openspec/specs/`.
- Next changes: `contamination-check` (D.2) and `efficient-deployment` (D.4).
