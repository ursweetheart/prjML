# Design

## Context

- `notebooks/vnhsge_scorer.ipynb` (change `vnhsge-repo-scoring`) is the template. Its cells:
  - mount Drive; `VN_DRIVE_ROOT`, `VN_PROJECT` and `VN_LIMIT` environment overrides with a `_limitN` suffix on outputs;
  - an embedded base64 zip of `src/` and `pyproject.toml`;
  - a data cell that uses `My Drive/vnhsge.jsonl` when its sha256 is `e9faba66…`, and otherwise rebuilds from VNHSGE commit `04c845d`;
  - a scoring cell that skips a model whose `.npz` cache already exists;
  - a report cell.
- The 0.5B cache `vnhsge__Qwen__Qwen2.5-0.5B.npz` exists on Drive in `My Drive/prjML/vnhsge/` and locally in `data/processed/cache/`. It holds `scores` (15,827 × 4 shifts × 4) and `ids`.
- Measured scoring times: VNHSGE with 0.5B took 8.8 min. MMLU (13,826 questions, shorter prompts) took 6.7 / 19.1 / 37.4 min for 0.5B / 1.5B / 3B, with a 3B peak of 6.78 GiB. Scaling by the 0.5B ratio (1.31) gives about 25 min for 1.5B and 49 min for 3B on VNHSGE.
- The MMLU three-model figures (`results/mmlu_3models.md`) came from an extra Colab cell that is not in the repo. Its McNemar line for 0.5B vs 1.5B (`n10 1149, n01 2816, p 4.47e-159`) is reproduced by `scipy.stats.binomtest(1149, 3965, 0.5)`, so the same exact test is used here.
- `scipy` is already a project dependency.
- Records carry `subject` (8 subjects), `exam_type` (`official` 1,396, `illustrative` 1,593, `practice` 12,838), `year`, `split` (calibration 7,909, test 7,918) and `level` (null everywhere).
- Question-type tags measured on `vnhsge.jsonl` with the spec's patterns: `negated` 489 questions (Biology 114, History 81, Chemistry 77, English 75, …), `formula` 5,416 (Mathematics 1,652, Chemistry 1,565, Physics 1,319, Biology 848). A lower-case "không" pattern would have matched 3,102, mostly ordinary words such as "không sừng"; the spec excludes it.
- The user's rule: notebooks target Colab, and the local machine runs only light checks.

## Goals / Non-Goals

**Goals:**
- Every D.3, D.5 and D.1-difficulty figure comes from repo code (`scorer.py`, `conformal.py`, the new `analysis.py`) and is reproducible from the three caches.
- One Colab session does all the scoring. A disconnect costs at most the model in progress.
- The notebook is checked before the user spends Colab time on it, without loading a model on the user's machine.

**Non-Goals:**
- Tuning anything on the test split. The abstention rule is fixed before looking at results (Decision 5).
- Class-conditional (per-subject) conformal calibration. It is mentioned as a fix in the report text only.

## Decisions

1. **Three models: Qwen2.5-0.5B, 1.5B and 3B.**
   - They match the MMLU run, so the two benchmarks can be compared, and all three load openly with no gate.
   - Alternatives: Llama-3.2-3B and Gemma-2-2B need manual license approval. Qwen3-4B is a different generation but takes longer to score. Both are mentioned as follow-ups.
   - Risk: "three models from one family" may count as weak diversity (see Risks).
2. **The reusable statistics go in `analysis.py`, and the notebook only orchestrates.** The MMLU McNemar cell was lost because it lived only in Colab. A module with `_self_test()` can be checked locally in seconds, and the notebook gets it through the embedded snapshot.
3. **Predictions use shift-average probabilities** (`exp(S).mean(1)`), as in the A.1/A.2 report and the MMLU run.
   - McNemar uses the argmax of those probabilities on all 15,827 questions.
   - Accuracy reports a 95% normal CI, and also the per-shift accuracies, so the spread across option orders is visible.
4. **Difficulty: the share of correct outcomes over 3 models × 4 shifts (12 outcomes).**
   - `easy` is a share of at least 0.75, `hard` at most 0.25, `medium` in between. With 12 outcomes this is ≥ 9 and ≤ 3 correct.
   - The tag is written to `vnhsge_difficulty.csv` (id, share, level), not into `vnhsge.jsonl`.
   - The report says plainly that this is difficulty *for these models*, not an official level. The level is used only to describe D.1 and is not an input to D.3 or D.5 figures, which avoids circular reasoning.
5. **Abstention rule fixed in advance:**
   - Answer only when the plain-score conformal set at alpha 0.1 is a singleton (`k = 1`); otherwise decline. The answer is the top option.
   - A sensitivity grid (alpha ∈ {0.05, 0.1, 0.2} × k ∈ {1, 2}) is reported as description, not used to choose. This respects the shared requirement that hyperparameters are chosen only on validation data: nothing is chosen.
   - Baseline: the same number of answered questions, chosen by highest max-probability. It shows whether set size adds anything over plain confidence.
   - Evaluated on the test split with the official calibration split's threshold.
6. **"Uncertain" (D.5) means a large mean set size at alpha 0.1.**
   - It is reported per subject, per exam type and per question-type tag, for each model, next to accuracy.
   - Lowest per-subject coverage is reported too, since MMLU showed under-coverage for humanities.
7. **The five re-splits use the same seeds 0–4 as the existing report**, and give mean (SD) for coverage and set size at both alphas and for each model. This is the "mean ± SD over ≥ 5 runs" evidence for the shared requirements.
8. **Smoke test without loading a model.**
   - Run the notebook locally with `VN_LIMIT=300`, a scratch `VN_DRIVE_ROOT`, and three `_limit300` caches written beforehand: the real 0.5B scores for the first 300 records, plus two synthetic caches (the 0.5B scores plus seeded noise).
   - The scoring cell then takes its cache-hit path, so only the data, analysis and report cells run. This takes seconds of CPU, which follows the user's rule.
   - Model loading and scoring are the same code as the proven `vnhsge_scorer.ipynb`.
9. **Model list in one place:** `MODELS = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"]`. Each cache is saved right after its model, then the model is freed. 3B runs last, so the slow run comes after the cheap ones are safe.

## Risks / Trade-offs

- [Three sizes of one family are judged too similar] → The report states it, and the McNemar results show the models differ significantly. A fourth model (Qwen3-4B, no gate) can be added later by appending to `MODELS`; the cache-skip design makes that a single extra run.
- [Colab disconnects during the 3B run] → The per-model cache means a rerun scores only what is missing. The notebook's first cell says to keep the tab active.
- [The `negated` tag has false positives] → English reading-passage questions can match "NOT" inside the passage. The tags are labelled as heuristics, and their counts per subject are printed so a reader can judge them.
- [Empirical difficulty depends on the evaluated models] → It is disclosed in the report and kept out of the D.3 and D.5 statistics (Decision 4).
- [Estimated runtime is off] → The notebook prints the time and peak GPU memory per model. These are recorded in `results/vnhsge_3models.md`.
- [Results show something unexpected, such as coverage far from 1 − alpha] → The results file records it as found. Nothing is re-run to change the numbers.
