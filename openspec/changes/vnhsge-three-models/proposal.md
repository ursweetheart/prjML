# Proposal

## Why

Part D is worth 30 points and is the least finished part of Topic 12. D.3 asks for at least three open-source models evaluated on the Vietnamese exams, with accuracy and confidence intervals, McNemar pairwise tests, conformal sets at alpha 0.05 and 0.1, and coverage per subject. So far only Qwen2.5-0.5B has been scored on VNHSGE (`results/vnhsge_qwen2.5-0.5b.md`). The three-model analysis exists only for MMLU, which is English, and its McNemar cell was never saved to the repo. D.5 (uncertain subjects and question types, plus an abstention rule from prediction-set size) has not started. D.1 has no difficulty tag: `level` is null in all 15,827 records. All three gaps can be filled from one set of log-probability caches, so a single Colab scoring run of two more models covers D.3, D.5 and the D.1 difficulty tag.

## What Changes

- Add a small analysis module with a self-test:
  - an exact McNemar test for two models on the same questions;
  - an empirical difficulty level per question, from how often the scored models answer it correctly;
  - heuristic question-type tags (formula, negated stem);
  - a selective-answering rule: answer only when the conformal prediction set is small, otherwise decline. It reports the answer rate and the accuracy on answered questions, next to a max-probability baseline at the same answer rate.
- Add `notebooks/vnhsge_three_models.ipynb`, built for a Colab T4 runtime (opened from VS Code), modelled on `notebooks/vnhsge_scorer.ipynb`:
  - it scores VNHSGE with Qwen2.5-1.5B and Qwen2.5-3B, and reuses the existing Qwen2.5-0.5B cache;
  - each model's cache is written to Drive as soon as it is done, so a disconnect resumes where it stopped;
  - it prints and saves a report covering D.3 (accuracy ± 95% CI per model, per subject and per exam type; McNemar for the three pairs; plain and APS conformal at alpha 0.1 and 0.05 on the official split, plus five random re-splits as mean (SD); coverage and set size per subject at both alphas), D.5 (set size per subject and per question type; the abstention rule and its baseline), and D.1 (difficulty distribution, overall and per subject);
  - it writes a per-question difficulty file.
- Record the results in `results/vnhsge_3models.md`, keep the raw report as `results/vnhsge_report_3models.txt`, and save the difficulty file as `results/vnhsge_difficulty.csv`.
- Update rows D.1, D.3 and D.5 and the shared-requirement rows of the local `docs/planning/requirements-matrix.md`.

Out of scope: D.2 (contamination), D.4 (quantized deployment), models outside the Qwen2.5 family, a VNHSGE datasheet and model card, the LaTeX write-up of Part D, and any change to `vnhsge.jsonl` (the difficulty tag goes in a side file so the dataset's sha256 stays the same).

## Capabilities

### New Capabilities

- `benchmark-analysis`: statistics that turn per-question model results into Part D findings: paired McNemar comparison, empirical difficulty levels, question-type tags, and selective answering based on prediction-set size.

### Modified Capabilities

None. `choice-scorer` and `conformal-prediction` are used as they are.

## Impact

- New code: `src/machinelearningproject/analysis.py` with `_self_test()`. It uses numpy and scipy, both already dependencies.
- New notebook: `notebooks/vnhsge_three_models.ipynb`, with the `src/` snapshot embedded like the other notebooks.
- New results: `results/vnhsge_3models.md`, `results/vnhsge_report_3models.txt` and `results/vnhsge_difficulty.csv` (about 16k rows, under 1 MB).
- On Drive: two more caches in `My Drive/prjML/vnhsge/` (about 1 MB each), the report and the difficulty file.
- Compute: about 75 minutes of Colab T4 time (estimated from the measured runs of 8.8 min for 0.5B on VNHSGE, and 19.1 and 37.4 min for 1.5B and 3B on MMLU), run by the user. Local work is limited to the module self-test and a no-model smoke run of the analysis cells, each a few seconds.
