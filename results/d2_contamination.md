# D.2 contamination control: three Qwen2.5 base models

Source: `notebooks/d2_contamination.ipynb`, run on Kaggle (GPU T4 x2, one GPU used) on 2 December 2026, 29 min.
Executed notebook with all outputs: `notebooks/d2_contamination_kaggle_run.ipynb`. `notebooks/d2_contamination.ipynb` is the same notebook with the stricter paraphrase filter of section 3.
Raw output: `results/d2_report_kaggle.txt` (Kaggle run) and `results/d2_report_local.txt` (parts 2 and 3 recomputed on CPU from the caches, see below).
Caches (not in git): `data/processed/kaggle_d2/prjML/d2/` (`do__*.npz`, `orig__*.npz`, `para__*.npz`, `vnhsge_paraphrases.csv`); D.3 caches `data/processed/cache/vnhsge__Qwen__Qwen2.5-*.npz`.
Data: VNHSGE sha256 `e9faba66…` (15,827 questions), Daily Oracle sha256 `6cb5d341…` (revision `455b35b2`).
All accuracies use the shift average of four cyclic option orders, as in D.3.

## 1. Before and after the training cutoff (Daily Oracle, English)

Qwen2.5 was released on 2024-09-19, so questions dated after it cannot be in its training data. The "pre" window has the same length and ends well before any cutoff estimate.

| Model | Pre 2023-02-19..2023-11-30 (n 2,255) | Post 2024-09-19..2025-06-30 (n 2,680) | Post − pre (95% CI) |
|---|---|---|---|
| Qwen2.5-0.5B | 0.4780 ± 0.0206 | 0.4922 ± 0.0189 | +0.0141 ± 0.0280 |
| Qwen2.5-1.5B | 0.5539 ± 0.0205 | 0.5989 ± 0.0186 | +0.0450 ± 0.0277 |
| Qwen2.5-3B | 0.5894 ± 0.0203 | 0.6198 ± 0.0184 | +0.0304 ± 0.0274 |

Accuracy does not fall after the cutoff; for 1.5B and 3B it is significantly higher. Memorised pre-cutoff answers would show the opposite sign. The rise is more likely a change in the question mix: per category (3B), the largest gains are in Other (0.441 → 0.571, n 59/212), Arts & Recreation (0.523 → 0.632) and Security & Defense (0.596 → 0.691). Chance is 0.25.

## 2. Option permutations (VNHSGE, D.3 caches, all 15,827 questions)

| Model | Accuracy, shift 0 / 1 / 2 / 3 | Original − mean(shifted) | McNemar p, shift 1 / 2 / 3 | Old-letter ratio, shift 1 / 2 / 3 |
|---|---|---|---|---|
| 0.5B | 0.3661 / 0.3644 / 0.3586 / 0.3570 | +0.0061 | 0.735 / 0.123 / 0.0615 | 0.986 / 1.012 / 1.023 |
| 1.5B | 0.4760 / 0.4710 / 0.4725 / 0.4710 | +0.0044 | 0.251 / 0.477 / 0.242 | 1.009 / 0.965 / 1.017 |
| 3B | 0.5528 / 0.5463 / 0.5424 / 0.5452 | +0.0081 | 0.107 / 0.0207 / 0.058 | 0.995 / 1.014 / 1.019 |

The original order is 0.4–0.8 pp better; only 3B at shift 2 reaches p < 0.05, and with nine tests that is expected by chance (Bonferroni threshold 0.0056). Old-letter ratio: among wrong answers after a shift, how often the model picks the letter where the right answer used to be, divided by what its position bias alone predicts (`analysis.old_letter`). All nine ratios are within 0.965–1.023, so the models do not remember answer letters.

## 3. Paraphrased stems (VNHSGE test, six subjects without formulas)

300 stems (50 per subject, seed 0) were rewritten once by Qwen2.5-7B-Instruct (NF4, greedy).
`analysis.paraphrase_problem` rejected 94; 206 pairs remain.

| Rejection reason | Count |
|---|---|
| length ratio outside 0.5–2 | 54 |
| option list or "Đáp án" in the rewrite | 22 |
| Chinese, Japanese or Korean characters | 9 |
| states an option's text that the original did not contain (answers the question) | 8 |
| echoes the instruction | 1 |

The last two rules were added after reading the Kaggle output. The run used the older filter, which kept 216 pairs, including "Men德尔 开发被称为" and seven rewrites that wrote the right answer into the stem. Accuracy was recomputed on the 206 clean pairs from the cached scores, so no rerun was needed.

| Model | Original | Paraphrase | Difference | McNemar n10 / n01, p |
|---|---|---|---|---|
| 0.5B | 0.4126 | 0.3786 | −0.0340 | 15 / 8, p 0.21 |
| 1.5B | 0.5049 | 0.4612 | −0.0437 | 17 / 8, p 0.108 |
| 3B | 0.5922 | 0.5825 | −0.0097 | 17 / 15, p 0.86 |

For the old filter (216 pairs), the differences were −0.023, −0.046 and −0.014, with p 0.44, 0.076 and 0.73.

All three models lose a little on the rewritten stems, but no difference is significant with 206 pairs. A paraphrase is also a slightly harder question: wording drifts, and some keep the meaning only approximately. A sample of 35 was read by hand; most are faithful, but one swapped "con rồng kinh tế" for a looser description. So the drop is an upper bound on memorisation of the exact wording.

## Verdict

No check finds memorisation: post-cutoff accuracy is not lower, the original option order gives almost no advantage, and the models do not stick to old answer letters. Paraphrasing costs 1–4 pp, which is not significant. These checks cannot rule out that the models learned the *content* of public Vietnamese exam material, which is what an exam tests anyway.

Limits: Daily Oracle is English forecasting, not Vietnamese exams; the paraphrase sample is small (206 pairs, only 23–32 discordant per model), so a drop of a few pp would go undetected; one paraphraser, one rewrite per question.
