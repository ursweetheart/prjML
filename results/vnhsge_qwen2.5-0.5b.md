# VNHSGE (Vietnamese) with Qwen2.5-0.5B, repo scorer: A.1 and A.2

- **Source.** `notebooks/vnhsge_scorer.ipynb`, run on Colab (Tesla T4) from VS Code on 29 November 2026 (UTC). Scoring took 8.8 min. Raw output: `results/vnhsge_report_qwen2.5-0.5b.txt`.
- **Cache.** `My Drive/prjML/vnhsge/vnhsge__Qwen__Qwen2.5-0.5B.npz`, a copy of which is in `data/processed/cache/`. `scores` is (15827, 4 shifts, 4) log-probabilities in the original option order. Recomputing from it locally gives the same accuracy, threshold and coverage.
- **Data.** `data/processed/vnhsge.jsonl`, 15,827 questions (calibration 7,909, test 7,918), sha256 `e9faba66…`.
- **Code.** `scorer.py` (Vietnamese template with the subject line), float16, zero-shot, four cyclic option shifts. Conformal sets from `conformal.py`.

## A.1 accuracy and position bias

| Figure | Value |
|---|---|
| Accuracy per shift 0..3 | 0.3661, 0.3644, 0.3586, 0.3570 |
| Accuracy of the shift average | 0.4076 ± 0.0077 (95% normal CI) |

Position bias at shift 0 (share of questions where the letter has the top probability / share where it is correct):

| | A | B | C | D |
|---|---|---|---|---|
| Predicted | 0.558 | 0.166 | 0.164 | 0.112 |
| Correct | 0.256 | 0.254 | 0.253 | 0.237 |

The model picks A for more than half the questions, although A is right for a quarter of them. Averaging the four shifts cancels much of this bias, which is why the shift average (0.408) beats every single shift (0.357–0.366).

Accuracy per subject (shift average):

| Subject | n | Accuracy |
|---|---|---|
| Biology | 1,845 | 0.3062 |
| Chemistry | 1,945 | 0.3116 |
| CivicEducation | 1,879 | 0.5482 |
| English | 2,491 | 0.5697 |
| Geography | 1,824 | 0.3580 |
| History | 1,971 | 0.4176 |
| Mathematics | 2,030 | 0.3507 |
| Physics | 1,842 | 0.3491 |

## A.2 conformal prediction (shift-average probabilities)

Official split, n_cal = 7,909, n_test = 7,918:

| alpha | Score | q_hat | Coverage | Mean set size | Empty sets |
|---|---|---|---|---|---|
| 0.10 | plain `1 - p` | 0.785 | 0.9009 | 3.111 | 0.000 |
| 0.10 | APS | 0.870 | 0.8939 | 3.231 | 0.000 |
| 0.05 | plain `1 - p` | 0.811 | 0.9519 | 3.410 | 0.000 |
| 0.05 | APS | 0.932 | 0.9481 | 3.581 | 0.000 |

Five random 50/50 re-splits, plain score, mean (SD):

| alpha | Coverage | Set size |
|---|---|---|
| 0.10 | 0.8999 (0.0053) | 3.106 (0.022) |
| 0.05 | 0.9518 (0.0048) | 3.411 (0.022) |

Reading the coverage:
- The guarantee of B.1 is `1 - alpha ≤ coverage ≤ 1 - alpha + 1/(n_cal + 1)`, which here is 0.90 to 0.90013 and 0.95 to 0.95013.
- It bounds the coverage expected over random splits. The five-split means (0.8999 and 0.9518) are within one standard error of the five-run mean (0.0053/√5 = 0.0024 and 0.0021) of that interval.
- One split's test coverage has its own sampling error of about 0.0034. So 0.9009 on the official split is not a violation.
- APS gives larger sets than the plain score at the same alpha, here 3.23 against 3.11.

Coverage per subject (alpha 0.1, plain score, one threshold for all subjects):

| Subject | n_test | Coverage | Mean size |
|---|---|---|---|
| Biology | 923 | 0.911 | 3.436 |
| Chemistry | 973 | 0.972 | 3.782 |
| CivicEducation | 940 | 0.839 | 2.319 |
| English | 1,246 | 0.843 | 2.160 |
| Geography | 913 | 0.882 | 3.187 |
| History | 986 | 0.820 | 2.625 |
| Mathematics | 1,016 | 0.995 | 3.932 |
| Physics | 921 | 0.958 | 3.710 |

The guarantee is marginal, over all subjects together, not per subject. The model is more confident in the subjects where it is more accurate (English, Civic Education, History), so a shared threshold gives smaller sets there and under-covers them (0.82–0.84). It over-covers the subjects where the model is near chance (Mathematics 0.995, Chemistry 0.972), with sets of almost all four options.

## Comparison with the earlier notebook scorer

The earlier VNHSGE figures (notes of the archived change `2026-11-27-conformal-and-speculative-decoding`) came from a scoring function inside `ai_scorer.ipynb`, not from `scorer.py`. The setup was otherwise the same (same model, same data, same split). That function's prompt had no subject line, and it cut prompts at 1,024 tokens.

| Figure | Notebook scorer | Repo scorer (this run) |
|---|---|---|
| Accuracy per shift 0..3 | 0.360, 0.359, 0.356, 0.354 | 0.366, 0.364, 0.359, 0.357 |
| Accuracy of the shift average | 0.406 | 0.408 |
| alpha 0.1 plain: coverage / size | 0.899 / 3.103 | 0.901 / 3.111 |
| alpha 0.1 APS: coverage / size | 0.891 / 3.239 | 0.894 / 3.231 |
| alpha 0.05 plain: coverage / size | 0.949 / 3.408 | 0.952 / 3.410 |
| alpha 0.05 APS: coverage / size | 0.948 / 3.602 | 0.948 / 3.581 |
| Re-splits alpha 0.1 plain: coverage / size | 0.9015 (0.0066) / 3.109 | 0.8999 (0.0053) / 3.106 |

The subject line raises per-shift accuracy by 0.3 to 0.6 points and changes the conformal figures by less than one point. Every conclusion stands. The report should cite this table's right-hand column, because it comes from the code in the repo.
