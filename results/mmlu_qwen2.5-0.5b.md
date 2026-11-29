# MMLU (English) with Qwen2.5-0.5B

Source: `notebooks/mmlu_scorer.ipynb`, run on Colab (Tesla T4, torch 2.14.1, transformers 5.22.1) on 28 November 2026.
Data: `data/processed/mmlu.jsonl`, 13,826 questions (calibration 6,901, test 6,925), archive sha256 `bec563ba…989b`.
Scorer: `scorer.py` (English template = lm-eval MMLU template), float16, zero-shot, four cyclic option shifts.

## A.1 check against lm-eval (100 seeded test questions)

| Figure | Value |
|---|---|
| Accuracy, our scorer / lm-eval | 0.500 / 0.500 (difference 0.000, 0 of 100 letters differ) → PASS |
| Batch 1 vs 8, max abs log-prob difference | float32 0.000030, float16 0.0211 |

## Accuracy (all 13,826 questions)

| Figure | Value |
|---|---|
| Accuracy per shift 0..3 | 0.4754, 0.4693, 0.4588, 0.4620 |
| Accuracy of the shift average | 0.4869 ± 0.0083 (95% normal CI) |
| Per category (shift average) | humanities 0.434, other 0.538, social sciences 0.563, STEM 0.443 |

Position bias, shift 0, without the 558 all/none-of-the-above questions (share predicted / share correct):
A 0.300 / 0.232, B 0.284 / 0.250, C 0.219 / 0.259, D 0.197 / 0.259.
The bias toward A is much weaker than on VNHSGE (A predicted 0.564 there).

## Conformal prediction (shift-average probabilities)

Official split, n_cal 6,901, n_test 6,925:

| alpha | Score | q_hat | Coverage | Mean size | Empty |
|---|---|---|---|---|---|
| 0.10 | plain 1 − p | 0.870 | 0.9006 | 2.804 | 0.000 |
| 0.10 | APS | 0.918 | 0.8969 | 2.880 | 0.003 |
| 0.05 | plain 1 − p | 0.901 | 0.9492 | 3.121 | 0.000 |
| 0.05 | APS | 0.959 | 0.9470 | 3.267 | 0.001 |

Five random 50/50 re-splits, plain score, mean (SD): alpha 0.1 coverage 0.8990 (0.0055), size 2.788 (0.027);
alpha 0.05 coverage 0.9494 (0.0041), size 3.106 (0.021).

Coverage per category, alpha 0.1, plain score, one shared threshold:

| Category | n_test | Coverage | Mean size |
|---|---|---|---|
| humanities | 2,334 | 0.862 | 2.835 |
| other | 1,514 | 0.914 | 2.656 |
| social_sciences | 1,524 | 0.917 | 2.549 |
| stem | 1,553 | 0.929 | 3.149 |

The marginal guarantee holds; humanities is under-covered (0.862), as some VNHSGE subjects were.

## Not saved

The `.npz` cache (`data/processed/cache/mmlu__Qwen__Qwen2.5-0.5B.npz`) exists only on the Colab VM: Drive was not
mounted. It is lost when the runtime ends unless it is mounted or downloaded.
