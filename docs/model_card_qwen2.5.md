# Model card: the Qwen2.5 models used in Part D

Following Mitchell et al. (2019), "Model cards for model reporting". We did not train or fine-tune any model. This card describes the released models **as we used them** and what we measured.

## Model details
| | Qwen2.5-0.5B | Qwen2.5-1.5B | Qwen2.5-3B |
|---|---|---|---|
| Parameters | 0.49 B | 1.54 B | 3.09 B |
| Layers, hidden size | 24, 896 | 28, 1,536 | 36, 2,048 |
| Query heads / KV heads (GQA), head size | 14 / 2, 64 | 12 / 2, 128 | 16 / 2, 128 |
| Vocabulary, tied input/output embedding | 151,936, yes | 151,936, yes | 151,936, yes |
| Licence (Hugging Face tag) | Apache-2.0 | Apache-2.0 | `other`: Qwen Research License |
| Role in the project | D.3 model, D.4 draft (Instruct) | D.3 model, D.4 quantization | D.3 model, D.4 quantization, D.4 target (Instruct) |

- **Developer.** Qwen team, Alibaba Cloud. Released 19 September 2024. Decoder-only Transformer with RoPE, SwiGLU, RMSNorm and grouped-query attention.
- **Versions used.**
  - The **base** checkpoints `Qwen/Qwen2.5-{0.5B,1.5B,3B}` for all scoring (D.2, D.3, D.4 part 1).
  - `Qwen2.5-3B-Instruct` and `Qwen2.5-0.5B-Instruct` for the speculative-decoding speed test (D.4 part 2).
  - `Qwen2.5-7B-Instruct`, loaded in 4-bit, only to write the paraphrased stems for D.2. It is never scored.
- **Training-data cutoff.** Not published. Third-party estimates run from December 2023 to June 2024. The release date, 19 September 2024, is the latest it can be. D.2 treats questions dated after 19 September 2024 as post-cutoff.

## Intended use in this project
- Zero-shot answering of four-option multiple-choice questions by the log-probability of the answer letters `A`–`D` after a fixed prompt (`scorer.py`). There is no sampling and no chain of thought, and four cyclic option orders are averaged.
- Research and coursework only. The Qwen Research License of the 3B model does not allow commercial use, and we do not redistribute any weights.
- **Out of scope.** Real exam advice or grading of students. Questions with figures, which were removed from the data. Literature essays.

## Factors
Results are broken down by subject (eight VNHSGE subjects), exam type (official, illustrative, practice), question type (contains a formula; negated stem), empirical difficulty, option order (four cyclic shifts) and precision (FP16, INT8, INT4).

## Metrics
- Accuracy with a 95% normal-approximation interval.
- Paired McNemar exact test between models.
- Split-conformal coverage and mean set size at α ∈ {0.05, 0.1}, with the plain score and APS, on the official split and on five random re-splits.
- ECE with 15 bins.
- Latency per question at batch size 1; weight and peak GPU memory.
- Speculative speedup and tokens per target call.

## Evaluation data
VNHSGE (15,827 questions, `docs/datasheet_vnhsge.md`), MMLU test (13,826, `docs/datasheet_mmlu.md`) and Daily Oracle (2,255 pre-cutoff and 2,680 post-cutoff questions, `docs/datasheet_dailyoracle.md`).

## Results (T4 GPU, float16)
| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| VNHSGE accuracy, 4-shift average | 0.4076 ± 0.0077 | 0.5062 ± 0.0078 | 0.5874 ± 0.0077 |
| MMLU accuracy, 4-shift average | 0.4869 ± 0.0083 | 0.6075 ± 0.0081 | 0.6614 ± 0.0079 |
| VNHSGE conformal α = 0.1, 5 re-splits: coverage (SD) | 0.8999 (0.0053) | 0.9009 (0.0047) | 0.8984 (0.0019) |
| VNHSGE conformal α = 0.1, official split: mean set size | 3.111 | 2.634 | 2.284 |
| VNHSGE scoring time (4 shifts), peak GPU memory | 8.8 min, not recorded | 27.8 min, 3.62 GiB | 54.5 min, 6.78 GiB |
| D.2 Daily Oracle accuracy, post − pre cutoff | +0.014 ± 0.028 | +0.045 ± 0.028 | +0.030 ± 0.027 |
| D.2 paraphrased − original stem (206 pairs), McNemar p | −0.034, p 0.21 | −0.044, p 0.11 | −0.010, p 0.86 |
| D.4 accuracy on 3,000 questions: FP16 / INT8 bnb / NF4 bnb | — | 0.484 / 0.481 / 0.458 | 0.553 / 0.550 / 0.531 |
| D.4 weight memory, GiB: FP16 / INT8 / NF4 | — | 2.88 / 1.66 / 1.05 | 5.75 / 3.16 / 1.87 |
| D.4 latency per question at batch size 1, ms: FP16 / INT8 / NF4 | — | 48 / 211 / 76 | 67 / 248 / 113 |

Every pair differs under McNemar (p ≤ 5e-93 on VNHSGE). The full tables are in `results/vnhsge_3models.md` and `results/mmlu_3models.md`. The D.2 contamination and D.4 deployment results are in `results/d2_contamination.md` and `results/d4_deployment.md`.

## Caveats and recommendations
- **Coverage is marginal.** The 90% conformal guarantee holds on average over all questions, not per subject. History is under-covered by all three models (0.820–0.842 at α = 0.1).
- **The abstention rule adds nothing over confidence.** Answering only when the α = 0.1 set holds one option does not beat answering the same number of most-confident questions (D.5).
- **One model family.** All three models are Qwen2.5, so the comparison says how size matters within one family, not across families.
- **Memorisation of the exact questions is not detected, but not ruled out.** VNHSGE and MMLU predate the models. D.2 finds no drop after the cutoff, no advantage for the original option order and no significant drop on paraphrases (206 pairs), but these checks cannot exclude that the models learned the material itself.
- **Quantization on a T4 saves memory, not time.** INT8 (bitsandbytes) keeps accuracy but is 4x slower at batch size 1; NF4 loses 2–3 pp. Speculative decoding with the 0.5B-Instruct draft gives at most 1.06x (`results/d4_deployment.md`).
- **Prompt format matters.** We score letters after a fixed Vietnamese or English prompt, so numbers are not comparable with published few-shot or chat-template results.
