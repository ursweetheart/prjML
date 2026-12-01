# VNHSGE (Vietnamese): three Qwen2.5 models, D.3, D.5 and D.1

Source: `notebooks/vnhsge_three_models.ipynb`, run on Colab (Tesla T4) from VS Code on 1 December 2026 (UTC). It used float16, zero-shot prompts and four cyclic option shifts. The 0.5B scores come from the earlier cache of `vnhsge_scorer.ipynb`.
Raw output: `results/vnhsge_report_3models.txt`. Difficulty per question: `results/vnhsge_difficulty.csv` (id, share_correct, level). Caches: `My Drive/prjML/vnhsge/vnhsge__Qwen__Qwen2.5-*.npz`. In each, `scores` is (15827, 4 shifts, 4) log-probabilities in the original option order.
Code: `scorer.py`, `conformal.py` (Part A) and `analysis.py` (McNemar, difficulty, tags, selective answering).
Data: `data/processed/vnhsge.jsonl`, 15,827 questions (calibration 7,909, test 7,918), sha256 `e9faba66…`.

## D.3 accuracy

| Model | Scoring time (4 shifts) | Peak GPU | Accuracy, shift avg ± 95% CI | Shift 0..3 |
|---|---|---|---|---|
| Qwen2.5-0.5B | 8.8 min | — | 0.4076 ± 0.0077 | 0.3661 0.3644 0.3586 0.3570 |
| Qwen2.5-1.5B | 27.8 min | 3.62 GiB | 0.5062 ± 0.0078 | 0.4760 0.4710 0.4725 0.4710 |
| Qwen2.5-3B | 54.5 min | 6.78 GiB | 0.5874 ± 0.0077 | 0.5528 0.5463 0.5424 0.5452 |

Accuracy per subject and per exam type (shift average):

| Group | n | 0.5B | 1.5B | 3B |
|---|---|---|---|---|
| Biology | 1,845 | 0.3062 | 0.4049 | 0.4867 |
| Chemistry | 1,945 | 0.3116 | 0.3923 | 0.4792 |
| CivicEducation | 1,879 | 0.5482 | 0.6626 | 0.7227 |
| English | 2,491 | 0.5697 | 0.7122 | 0.7884 |
| Geography | 1,824 | 0.3580 | 0.4923 | 0.5493 |
| History | 1,971 | 0.4176 | 0.5388 | 0.6078 |
| Mathematics | 2,030 | 0.3507 | 0.3956 | 0.5025 |
| Physics | 1,842 | 0.3491 | 0.3909 | 0.5016 |
| exam: illustrative | 1,593 | 0.4206 | 0.5556 | 0.6334 |
| exam: official | 1,396 | 0.4649 | 0.5659 | 0.6640 |
| exam: practice | 12,838 | 0.3998 | 0.4936 | 0.5733 |

### McNemar, exact binomial test (all 15,827 questions)

| Pair | n10 (only first right) | n01 (only second right) | p |
|---|---|---|---|
| 0.5B vs 1.5B | 1,834 | 3,395 | 8.92e-105 |
| 0.5B vs 3B | 1,519 | 4,364 | 8.11e-314 |
| 1.5B vs 3B | 1,359 | 2,643 | 4.8e-93 |

### Conformal prediction (shift-average probabilities)

Official split (n_cal 7,909, n_test 7,918) and five random 50/50 re-splits (seeds 0–4, plain score, mean (SD)):

| Model | alpha | plain: q / coverage / size | APS: q / coverage / size | 5 re-splits: coverage, size |
|---|---|---|---|---|
| 0.5B | 0.10 | 0.785 / 0.9009 / 3.111 | 0.870 / 0.8939 / 3.231 | 0.8999 (0.0053), 3.106 (0.022) |
| 0.5B | 0.05 | 0.811 / 0.9519 / 3.410 | 0.932 / 0.9481 / 3.581 | 0.9518 (0.0048), 3.411 (0.022) |
| 1.5B | 0.10 | 0.817 / 0.8996 / 2.634 | 0.882 / 0.8985 / 2.803 | 0.9009 (0.0047), 2.631 (0.015) |
| 1.5B | 0.05 | 0.859 / 0.9502 / 2.992 | 0.939 / 0.9492 / 3.208 | 0.9511 (0.0012), 2.987 (0.010) |
| 3B | 0.10 | 0.811 / 0.8910 / 2.284 | 0.856 / 0.8964 / 2.472 | 0.8984 (0.0019), 2.299 (0.009) |
| 3B | 0.05 | 0.855 / 0.9462 / 2.673 | 0.923 / 0.9494 / 2.933 | 0.9504 (0.0030), 2.693 (0.014) |

Empty sets: none with the plain score. APS leaves at most 0.008 of the sets empty (3B, alpha 0.1).

Coverage per subject on the test split, plain score, one shared threshold (coverage / mean size):

| Subject | n_test | alpha 0.1: 0.5B | 1.5B | 3B | alpha 0.05: 0.5B | 1.5B | 3B |
|---|---|---|---|---|---|---|---|
| Biology | 923 | 0.911 / 3.44 | 0.881 / 3.01 | 0.880 / 2.71 | 0.966 / 3.74 | 0.941 / 3.40 | 0.948 / 3.20 |
| Chemistry | 973 | 0.972 / 3.78 | 0.953 / 3.36 | 0.914 / 2.87 | 0.996 / 3.93 | 0.990 / 3.68 | 0.974 / 3.33 |
| CivicEducation | 940 | 0.839 / 2.32 | 0.878 / 1.84 | 0.881 / 1.62 | 0.921 / 2.81 | 0.928 / 2.16 | 0.923 / 1.92 |
| English | 1,246 | 0.843 / 2.16 | 0.929 / 1.89 | 0.953 / 1.77 | 0.893 / 2.48 | 0.950 / 2.06 | 0.971 / 1.93 |
| Geography | 913 | 0.882 / 3.19 | 0.858 / 2.59 | 0.854 / 2.23 | 0.961 / 3.56 | 0.930 / 3.05 | 0.921 / 2.69 |
| History | 986 | 0.820 / 2.62 | 0.842 / 2.20 | 0.842 / 1.94 | 0.906 / 3.13 | 0.908 / 2.64 | 0.908 / 2.32 |
| Mathematics | 1,016 | 0.995 / 3.93 | 0.930 / 3.25 | 0.882 / 2.55 | 0.999 / 3.99 | 0.987 / 3.68 | 0.959 / 3.02 |
| Physics | 921 | 0.958 / 3.71 | 0.914 / 3.13 | 0.904 / 2.74 | 0.990 / 3.91 | 0.965 / 3.53 | 0.957 / 3.19 |

## D.5 uncertain subjects and question types

Mean set size (alpha 0.1, plain score, test split) and accuracy per group. Subject rows are in the table above. Question-type tags are heuristics from `analysis.question_tags`: `formula` means the question or an option contains `$`, and `negated` means the stem asks for the false or excluded option.

| Group | n_test | 0.5B size / acc | 1.5B size / acc | 3B size / acc |
|---|---|---|---|---|
| exam: illustrative | 798 | 3.10 / 0.420 | 2.52 / 0.556 | 2.17 / 0.622 |
| exam: official | 699 | 3.19 / 0.458 | 2.57 / 0.568 | 2.08 / 0.660 |
| exam: practice | 6,421 | 3.10 / 0.395 | 2.66 / 0.488 | 2.32 / 0.573 |
| formula: yes | 2,728 | 3.85 / 0.321 | 3.36 / 0.368 | 2.84 / 0.473 |
| formula: no | 5,190 | 2.72 / 0.446 | 2.25 / 0.572 | 1.99 / 0.645 |
| negated: yes | 238 | 3.12 / 0.437 | 2.54 / 0.563 | 2.20 / 0.618 |
| negated: no | 7,680 | 3.11 / 0.402 | 2.64 / 0.500 | 2.29 / 0.585 |

Tag counts over all records (formula / negated): Biology 848 / 114, Chemistry 1565 / 77, CivicEducation 1 / 30, English 31 / 75, Geography 0 / 54, History 0 / 81, Mathematics 1652 / 11, Physics 1319 / 47.

### Abstention rule, fixed before the run

Rule: answer with the top option only when the alpha 0.1 plain-score set has exactly one option. Otherwise decline. The threshold comes from the calibration split, and the rule is evaluated on the test split. The baseline answers the same number of questions, picking those with the largest maximum probability.

| Model | Answer rate | Accuracy on answered | Baseline accuracy | Accuracy, all test questions |
|---|---|---|---|---|
| 0.5B | 0.091 | 0.7981 | 0.8162 | 0.4028 |
| 1.5B | 0.212 | 0.8711 | 0.8765 | 0.5020 |
| 3B | 0.298 | 0.8886 | 0.8979 | 0.5856 |

Sensitivity grid. It only describes the results: nothing was chosen from it. Each cell gives answer rate / accuracy on answered / baseline:

| Model | alpha 0.2, k 1 | alpha 0.2, k 2 | alpha 0.1, k 1 | alpha 0.1, k 2 | alpha 0.05, k 1 | alpha 0.05, k 2 |
|---|---|---|---|---|---|---|
| 0.5B | 0.152 / 0.6975 / 0.7417 | 0.489 / 0.4992 / 0.5111 | 0.091 / 0.7981 / 0.8162 | 0.288 / 0.5962 / 0.6107 | 0.059 / 0.8514 / 0.8620 | 0.179 / 0.6780 / 0.7027 |
| 1.5B | 0.290 / 0.8087 / 0.8161 | 0.674 / 0.5989 / 0.6045 | 0.212 / 0.8711 / 0.8765 | 0.461 / 0.6965 / 0.7072 | 0.156 / 0.9188 / 0.9156 | 0.332 / 0.7677 / 0.7841 |
| 3B | 0.415 / 0.8070 / 0.8335 | 0.844 / 0.6328 / 0.6334 | 0.298 / 0.8886 / 0.8979 | 0.589 / 0.7350 / 0.7402 | 0.228 / 0.9312 / 0.9318 | 0.442 / 0.8033 / 0.8210 |

## D.1 empirical difficulty

Difficulty is the share of correct outcomes over 3 models × 4 shifts, so 12 outcomes per question. `easy` means a share of at least 0.75 (9 or more correct), and `hard` means at most 0.25 (3 or fewer).

| Level | Questions | Share |
|---|---|---|
| easy | 3693 | 0.233 |
| medium | 6586 | 0.416 |
| hard | 5548 | 0.351 |

Per subject (easy / medium / hard): Biology 0.118 / 0.436 / 0.446, Chemistry 0.078 / 0.464 / 0.458, CivicEducation 0.462 / 0.318 / 0.220, English 0.518 / 0.283 / 0.199, Geography 0.201 / 0.428 / 0.371, History 0.286 / 0.393 / 0.321, Mathematics 0.036 / 0.544 / 0.420, Physics 0.087 / 0.497 / 0.416.

## Reading

- **Accuracy rises with model size.** It rises for every subject and every exam type. Every pair of models differs far beyond chance in the McNemar test. At each size, accuracy is lower than on MMLU (`results/mmlu_3models.md`). For every model, the shift average beats each single shift, as it did for 0.5B in A.1.
- **Marginal coverage holds.** The five re-splits give 0.8984–0.9009 at alpha 0.1 and 0.9504–0.9518 at alpha 0.05. Sets shrink as the model improves: 3.111 → 2.634 → 2.284 at alpha 0.1.
  - On the official split, 3B reaches only 0.8910 at alpha 0.1. The official split is itself a seeded random split, stratified by subject and exam type, so the halves are exchangeable and the guarantee applies.
  - The guarantee bounds the coverage expected over splits. One split's coverage carries the sampling error of both its calibration half and its test half, so this single value is not a violation. The re-split mean for 3B (0.8984) is the figure to cite.
- **Coverage is not guaranteed per subject.** History is under-covered by all three models at alpha 0.1: 0.820 / 0.842 / 0.842. Geography and Biology fall further below the 1 − alpha target as the models grow, while English rises above it.
  - With 0.5B, Mathematics and Chemistry are over-covered, with sets of nearly all four options, because the model is near chance there.
  - Class-conditional (per-subject) calibration would fix this. It is a follow-up, not done here.
- **What is uncertain (D.5).**
  - Questions with formulas have the largest sets and the lowest accuracy for every model. So do Mathematics, Physics, Chemistry and Biology.
  - English and Civic Education have the smallest sets.
  - Negated stems are not harder here: their accuracy is slightly higher. That tag is a heuristic, and it covers only 238 test questions.
- **The abstention rule works but adds nothing over plain confidence.** Answering only singletons gives 0.7981–0.8886 accuracy at answer rates of 0.091–0.298. However, the baseline at the same answer rate is as accurate or more so in every fixed-rule row, and in all but one cell of the grid (1.5B, alpha 0.05, k 1).
  - The reason: with the plain score, a singleton set means only the top option clears the threshold, which ranks questions almost the same way as the maximum probability.
  - So the value of conformal sets here is the coverage guarantee on the sets, not a better way to choose which questions to answer.
- **Difficulty caveat (D.1).** The level is difficulty *for these three models*, not an official exam level: `level` is empty in the source data.
  - "hard" includes questions where the models are at or below chance, such as most of Mathematics, Chemistry and Biology.
  - The level only describes D.1. It is not an input to any D.3 or D.5 figure.
- **One-family caveat.** All three models are Qwen2.5 sizes, so this measures scale within one family, not different model designs. A model from another family (for example Qwen3-4B, or Llama-3.2-3B after license approval) can be added by appending it to `MODELS`. The cached models are skipped.
