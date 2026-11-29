# MMLU (English): three Qwen2.5 models

Source: `notebooks/mmlu_scorer.ipynb` plus an extra Colab cell (T4, float16, zero-shot, four cyclic option shifts), 28 November 2026.
Raw output: `results/mmlu_report_3models.txt`. Cache: `data/processed/cache/mmlu__Qwen__Qwen2.5-*.npz` (`scores` is (13826, 4 shifts, 4) log-probs in the original option order; `ids` gives the record order).
One question (`mmlu:management_test:39`) was scored with a U+0085 character that the converter now writes as a line break; every other prompt is identical to the current `mmlu.jsonl`.

| Model | Scoring time (4 shifts) | Peak GPU | Accuracy, shift avg ± 95% CI | Shift 0..3 | Share predicted A/B/C/D (shift 0) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 6.7 min | — | 0.4869 ± 0.0083 | 0.475 0.469 0.459 0.462 | 0.29 0.28 0.22 0.21 |
| Qwen2.5-1.5B | 19.1 min | 3.62 GiB | 0.6075 ± 0.0081 | 0.596 0.595 0.586 0.582 | 0.23 0.33 0.21 0.23 |
| Qwen2.5-3B | 37.4 min | 6.78 GiB | 0.6614 ± 0.0079 | 0.651 0.651 0.643 0.642 | 0.22 0.31 0.23 0.24 |

Gold answers: A 0.23, B 0.25, C 0.26, D 0.27.

Accuracy per category (shift average):

| Model | humanities | other | social sciences | STEM |
|---|---|---|---|---|
| 0.5B | 0.434 | 0.538 | 0.563 | 0.443 |
| 1.5B | 0.538 | 0.661 | 0.711 | 0.557 |
| 3B | 0.584 | 0.713 | 0.775 | 0.615 |

## McNemar, exact binomial test (all 13,826 questions)

| Pair | n10 (only first right) | n01 (only second right) | p |
|---|---|---|---|
| 0.5B vs 1.5B | 1,149 | 2,816 | 4.5e-159 |
| 0.5B vs 3B | 1,093 | 3,505 | 4.1e-291 |
| 1.5B vs 3B | 814 | 1,559 | 1.6e-53 |

## Conformal prediction (shift-average probabilities)

Official split (n_cal 6,901, n_test 6,925) and five random 50/50 re-splits (plain score, mean (SD)):

| Model | alpha | plain: q / coverage / size | APS: q / coverage / size | 5 re-splits: coverage, size |
|---|---|---|---|---|
| 0.5B | 0.10 | 0.870 / 0.9006 / 2.804 | 0.918 / 0.8969 / 2.880 | 0.8990 (0.0055), 2.788 (0.027) |
| 0.5B | 0.05 | 0.901 / 0.9492 / 3.121 | 0.959 / 0.9470 / 3.267 | 0.9494 (0.0041), 3.106 (0.021) |
| 1.5B | 0.10 | 0.877 / 0.9038 / 2.214 | 0.937 / 0.9005 / 2.376 | 0.9040 (0.0069), 2.218 (0.024) |
| 1.5B | 0.05 | 0.948 / 0.9529 / 2.709 | 0.975 / 0.9502 / 2.799 | 0.9509 (0.0054), 2.702 (0.036) |
| 3B | 0.10 | 0.850 / 0.8992 / 1.963 | 0.914 / 0.8978 / 2.150 | 0.9025 (0.0048), 1.975 (0.012) |
| 3B | 0.05 | 0.923 / 0.9525 / 2.440 | 0.963 / 0.9503 / 2.569 | 0.9500 (0.0043), 2.409 (0.021) |

Coverage per category at alpha 0.1, plain score, one shared threshold (coverage / mean size):

| Model | humanities | other | social sciences | STEM |
|---|---|---|---|---|
| 0.5B | 0.862 / 2.84 | 0.914 / 2.66 | 0.917 / 2.55 | 0.929 / 3.15 |
| 1.5B | 0.865 / 2.37 | 0.923 / 2.04 | 0.912 / 1.85 | 0.934 / 2.51 |
| 3B | 0.860 / 2.15 | 0.910 / 1.79 | 0.931 / 1.64 | 0.917 / 2.17 |

## Reading

- Accuracy rises with size, and every pair differs far beyond chance (McNemar). The 0.5B → 3B gain is 17.5 points.
- Marginal coverage holds for every model and both alphas (0.899–0.953); sets shrink as the model gets better (size 2.80 → 1.96 at alpha 0.1), which is the expected "better model, smaller sets" pattern.
- Humanities is under-covered (about 0.86) for all three models with a shared threshold: the guarantee is marginal, not per category. Class-conditional (per-category) calibration would fix this and is a candidate for D.5.
- Position bias is small on MMLU for all sizes; the larger models lean toward B (0.31–0.33 predicted vs 0.25 gold), not A.
