# D.4 efficient deployment: quantization and speculative decoding

Source: `notebooks/d4_deployment.ipynb`, run on Kaggle (Tesla T4, one GPU used) on 2 December 2026. The run took 60 min.
Executed notebook with all outputs: `notebooks/d4_deployment.ipynb`.
Raw output: `results/d4_report_kaggle.txt`. Per-question speculative runs: `results/d4_spec_runs.csv`.
Score caches are not in git: `data/processed/kaggle_d4/prjML/d4/quant__*.npz`.
Data: VNHSGE, sha256 `e9faba66…`.

## Part 1: quantization (3,000 random VNHSGE test questions, seed 0, original option order)

Latency is per question at batch size 1, measured on 100 questions after 5 warm-up runs. Memory is in GiB.

| Model | Setting | Accuracy ± 95% CI | vs FP16: n10 / n01, p | ECE | Latency p50 / p90 ms | Weights | Peak |
|---|---|---|---|---|---|---|---|
| 1.5B | FP16 | 0.4840 ± 0.0179 | — | 0.036 | 48.2 / 51.3 | 2.88 | 2.93 |
| 1.5B | INT8 bnb | 0.4807 ± 0.0179 | 71 / 61, p 0.43 | 0.039 | 210.9 / 219.1 | 1.66 | 1.74 |
| 1.5B | NF4 bnb | 0.4580 ± 0.0178 | 243 / 165, p 1.3e-4 | 0.055 | 76.1 / 81.5 | 1.05 | 1.20 |
| 1.5B | INT8 A.3 | 0.4820 ± 0.0179 | 18 / 12, p 0.36 | 0.038 | (FP16) | 1.69* | (FP16) |
| 1.5B | INT4 A.3 | 0.4440 ± 0.0178 | 302 / 182, p 5.5e-8 | 0.078 | (FP16) | 1.08* | (FP16) |
| 3B | FP16 | 0.5533 ± 0.0178 | — | 0.032 | 66.8 / 115.9 | 5.75 | 5.92 |
| 3B | INT8 bnb | 0.5503 ± 0.0178 | 107 / 98, p 0.58 | 0.036 | 248.4 / 268.6 | 3.16 | 3.30 |
| 3B | NF4 bnb | 0.5313 ± 0.0179 | 235 / 169, p 0.0012 | 0.031 | 113.3 / 165.8 | 1.87 | 2.14 |
| 3B | INT8 A.3 | 0.5533 ± 0.0178 | 22 / 22, p 1 | 0.031 | (FP16) | 3.24* | (FP16) |
| 3B | INT4 A.3 | 0.5097 ± 0.0179 | 368 / 237, p 1.1e-7 | 0.028 | (FP16) | 1.95* | (FP16) |

\* For the A.3 rows, the weights column is the packed size: the integers plus one FP16 scale per 64 weights for the quantized Linear layers, and FP16 for everything else. The A.3 settings run as dequantized FP16 weights, so their latency and peak memory are FP16's and say nothing about A.3.

What the table shows:

- **8-bit is free in accuracy.** Neither INT8 setting differs from FP16. For our INT8 on 3B, the discordant pairs are exactly balanced (22 / 22).
- **4-bit costs accuracy.** NF4 costs 2.2–2.6 pp and our symmetric INT4 costs 4.0–4.4 pp, both significant. At the same group size of 64, NF4 beats uniform INT4: its 16 levels sit at quantiles of a normal distribution, which fits the bell-shaped weights better than the evenly spaced levels whose error B.4 computes as Δ²/12.
- **Calibration barely moves.** ECE stays at 0.03–0.04, except for 1.5B INT4 A.3 (0.078) and 1.5B NF4 (0.055).
- **Memory.** INT8 cuts weight memory by 42–45% and NF4 by 64–68%. Not all weights are quantized: the embeddings stay in FP16 and are a large share of a small model. That is why the savings fall short of the ideal 50% and 75%.
- **Latency.** On a T4 at batch size 1, both bitsandbytes settings are slower than FP16: INT8 is 4.4x slower on 1.5B and 3.7x slower on 3B, and NF4 is 1.6–1.7x slower. Quantization here buys memory, not speed. LLM.int8 splits every matrix product into an INT8 part and an FP16 outlier part, and NF4 dequantizes every weight on each call. Batched scoring of the 3,000 questions shows the same order: FP16 78 s / 163 s, INT8 101 s / 172 s, NF4 84 s / 164 s.

## Part 2: speculative decoding

Setup: target Qwen2.5-3B-Instruct, draft Qwen2.5-0.5B-Instruct, greedy, 30 Mathematics questions, a step-by-step prompt, and at most 256 new tokens (23 of the 30 answers hit that cap).

- Target alone: 7,300 tokens in 377.5 s, i.e. 19.3 tokens/s.
- Measured draft cost: c = 0.661 target forward passes per draft token.

| γ | Time s | Tokens/s | Speedup | Tokens per target call | Implied a (B.3) | C.3 prediction | Identical text | Questions faster than target |
|---|---|---|---|---|---|---|---|---|
| 2 | 357.3 | 20.4 | 1.06x | 2.450 | 0.804 | 1.06x | 26/30 | 23/30 |
| 4 | 405.6 | 18.0 | 0.93x | 3.378 | 0.803 | 0.93x | 23/30 | 9/30 |
| 8 | 547.9 | 13.3 | 0.69x | 4.284 | 0.797 | 0.68x | 22/30 | 1/30 |

What the table shows:

- **The acceptance rate is stable.** a ≈ 0.80 at all three γ, which is what B.3's constant-acceptance model assumes.
- **The C.3 formula predicts the wall-clock speedup to within 0.01x** once the measured c is plugged in: tokens per call / (1 + γc).
- **The speedup is small because the draft is expensive.** The 0.5B draft is 1/6 of the target's parameters but costs 2/3 of a target pass per token. At batch size 1 on a T4, both models are limited by kernel launches and memory traffic, not by arithmetic, so a 24-layer draft is not much cheaper than a 36-layer target. With c = 0.66, the smallest γ is best: C.3 predicts 1.08x at γ = 1 and 1.06x at γ = 2. From γ = 4 on, speculative decoding is slower than the target alone. With the same a, C.3 predicts that a draft with c ≈ 0.1 would give about 2.4x at γ = 4.
- **Identical text.** Greedy speculative decoding should reproduce the target's text exactly; B.2 shows this in exact arithmetic. 4–8 of the 30 answers differ. Only one differs in length, at γ = 4 and γ = 8. The most likely cause is FP16 rounding: verifying γ + 1 tokens in one forward pass uses different kernels than decoding one token at a time, and near-ties in the argmax can flip. This was not checked token by token. A.4's χ² test, in FP32 on CPU, did confirm that the distribution is preserved.

## Verdict

For deploying a 1.5B–3B model on a T4:

- **Memory:** INT8 or NF4. INT8 loses no accuracy and NF4 loses 2–3 pp.
- **Speed:** FP16. With this pair and this hardware, speculative decoding gives at most 6%.

The theory of Parts B and C predicts all of these numbers: B.4 for the quantization error, and B.3 with C.3 for the speedup.
