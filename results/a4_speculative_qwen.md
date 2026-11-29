# A.4 on real models: the repo's `speculative_decode`, Qwen2.5-0.5B draft and Qwen2.5-1.5B target

- **Source.** `notebooks/a4_speculative_check.ipynb`, run on Colab (Tesla T4) from VS Code on 29 November 2026 (UTC). Raw output: `results/a4_report_qwen.txt`.
- **Code under test.** `speculative.speculative_decode` and `speculative._chi_test` from the repo, imported from the notebook's embedded snapshot. They are not re-implemented. Each model is wrapped as a callable that runs a real forward pass and returns only the rows the module reads (the last row for the draft, the last gamma + 1 for the target). Any other row raises.
- **Models.** Both in fp32, with identical tokenizers (checked). The logits size is 151,936.

## One step (n_new 1, gamma 1), N = 200,000

Prompt: `Câu hỏi: Thủ đô của Việt Nam là thành phố nào?\nĐáp án:` (18 tokens), the same as the old notebook.

| Check | Result |
|---|---|
| Runs | 200,000 in 8.0 min; 3,178 distinct draft tokens, each scored by a real target forward |
| Output token vs exact target distribution p | chi2 286.4 over 309 bins with expected count ≥ 5 (the rest pooled), **p-value 0.817** |
| Control: draft alone vs p | chi2 194,846.7, p-value 0.00e+00 |
| Acceptance rate vs 1 − TV(p, q) | **0.8263 vs 0.8275** (accepted 165,250, rejected 34,750) |
| Prefix row with the next token appended vs prefix alone | max difference 0.00e+00 |

Top-5 target tokens:

| Token | p | Empirical |
|---|---|---|
| ` Thủ` | 0.6084 | 0.6089 |
| ` Thành` | 0.1312 | 0.1314 |
| ` Hà` | 0.1019 | 0.1010 |
| ` thủ` | 0.0161 | 0.0164 |
| ` T` | 0.0105 | 0.0105 |

Reading:
- **Output distribution.** The test cannot tell the output from the target distribution (p = 0.817). The control has power: sampling from the draft alone is rejected outright. So the output of `speculative_decode` follows p, not q, as proof B.2 says.
- **Acceptance rate.** One run's acceptance rate has a standard error of √(0.8275 · 0.1725 / 200,000) ≈ 0.00085. The gap of 0.0012 is about 1.4 standard errors, which matches B.2's acceptance probability 1 − TV(p, q).
- **Prefix row.** The row after the prompt is identical in every forward pass, whatever token is appended. So every acceptance decision used the same p.

## Full loop (gamma 4, 40 new tokens, 5 Vietnamese prompts)

| Figure | Value |
|---|---|
| Target calls / drafted / accepted / rejected | 65 / 260 / 138 / 41 |
| Acceptance rate a = accepted / (accepted + rejected) | 0.771 |
| New tokens per target call | 3.08 |
| B.3 formula (1 − a^(γ+1)) / (1 − a) at a = 0.771 | 3.18 |

- The measured tokens per target call (3.08) is close to the B.3 value (3.18). They are not expected to match exactly: B.3 assumes an independent, constant a, and the last round of each prompt is cut to 40 tokens.
- The generated text is incoherent. Sampling at temperature 1 from a 1.5B base model does that, and it says nothing about correctness.

## Comparison with the old notebook check

The old check (cell 53 of `ai_scorer.ipynb`) used the same prompt and N, in fp16, but re-implemented one step in torch instead of calling the module.

| Figure | Old (notebook code, fp16) | New (repo module, fp32) |
|---|---|---|
| Chi-square p-value, output vs p | 0.436 (133 bins, expected count ≥ 20) | 0.817 (309 bins, expected count ≥ 5) |
| Control p-value | 0 | 0 |
| Acceptance rate vs 1 − TV | 0.8285 vs 0.8285 | 0.8263 vs 0.8275 |
| Full loop: tokens per target call | 2.73 (1 prompt, 30 tokens; rate printed as accepted/drafted = 0.43) | 3.08 (5 prompts, 40 tokens; a = 0.771) |

The conclusion is the same, and it now rests on the repo module. The p-values differ because the bins differ (expected count ≥ 20 against ≥ 5) and because a new sample was drawn. 1 − TV moves from 0.8285 to 0.8275 because of the precision change (fp16 against fp32). The old full-loop "acceptance 0.43" was accepted / drafted. That counts draft tokens after a rejection, which are never judged, so it is not the rate a of B.3.
