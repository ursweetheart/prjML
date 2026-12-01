# Design

## Context

- `scorer.score_records(model, tok, records, shifts, batch_size, max_tokens)` returns `(N, shifts, 4)` log-probabilities in the original option order. `letter_logprobs` pads on the left, sorts prompts by length, and has no length cap.
- `conformal.conformal(P, gold, cal, test, alpha, score_fn, rng)` returns `q_hat`, the sets and the hits. `lac_scores` (plain) and `aps_scores` are the two score functions. `coverage`, `mean_size` and `empty_fraction` summarise the sets.
- `notebooks/mmlu_scorer.ipynb` (Tùng) already does the same pipeline for MMLU. It embeds `src/` as a base64 zip, scores with fp16 on a T4 using `batch_size=16, max_tokens=8192`, caches one `.npz` per model, and prints the A.1 and A.2 figures. Its analysis cell uses `category` and `refers_to_options`, which VNHSGE records do not have. VNHSGE has `subject` (8 subjects) and no flag.
- `vnhsge.jsonl` on this machine: 15,827 records, sha256 `e9faba66b80940632c07cd376c05ebf5609c1d863baf5f0299796d91183644e3`, the same hash the dataset change recorded. It was built from VNHSGE commit `04c845dccd5bf7b619e1e6b3ddae4d53c1264620`.
- The user's Drive holds `vnhsge.jsonl` in the root at the same byte size (14,417,584), uploaded on 26/11. Its hash is not known.
- Prompt lengths with `record_prompt`: mean 143.5 tokens, 99th percentile 650, maximum 1,132. Seven prompts are longer than 1,024 tokens; the old notebook cut those, and the repo scorer does not.
- The old figures to compare against (notebook scorer, same model) are: accuracy 0.360, 0.359, 0.356, 0.354 per shift and 0.406 for the shift average; plain conformal at alpha 0.1 gives coverage 0.899 and size 3.103.
- The Drive connector cannot upload files over 10 MB, but it can read small text files and download them.
- The user runs Colab from VS Code (extension `google.colab` 0.9.7). The extension's Drive mount snippet is the same `drive.mount('/content/drive')` call the notebooks use.

- **A.4 (added 2026-11-30).**
  - `speculative.speculative_decode(target_probs, draft_probs, prefix, n_new, gamma, rng)` takes two callables. Each returns an array whose row j is the next-token distribution after position j. It reads `draft_probs(cur)[-1]`, `P.shape[-1]`, `P[n - 1 + i]` for i < gamma, and `P[-1]`, so only the last gamma + 1 rows of a target call and the last row of a draft call are ever read.
  - The old real-model check (cell 53 of `ai_scorer.ipynb`) used the prompt `Câu hỏi: Thủ đô của Việt Nam là thành phố nào?\nĐáp án:` (18 tokens), N = 200,000, fp16. It reported chi-square 135.0 over 133 bins (p = 0.436), control p = 0, and acceptance 0.8285 against 1 − TV = 0.8285. Its full loop gave 11 target calls, 44 drafted, 19 accepted and 2.73 tokens per call, with the prompt `Thủ đô của Việt Nam là`, gamma 4 and 30 new tokens.
  - Measured on this machine (fp32): at N = 200,000 the draft proposes 3,215 distinct tokens, so the one-step check needs about 3,215 target forwards. On CPU one 1.5B forward over 19 tokens takes 1.69 s (about 90 min in total). On a T4 it is a few minutes. Both models in fp16 need about 4.1 GB, more than this machine's 4 GB GPU.

## Goals / Non-Goals

**Goals:**
- Every A.1 and A.2 figure for VNHSGE comes from `scorer.py` and `conformal.py` as they are in the repo.
- The notebook is checked on this machine before the user spends Colab time on it.
- The results reach the repo without the user copying output by hand.

**Non-Goals:**
- Making the new figures match the old ones. The prompts differ (the new one has a subject line), so they are expected to differ.

## Decisions

- **Copy the MMLU notebook's structure and adapt it.** The cells are: mount Drive; snapshot; data; scoring with cache; analysis; save. Changes from the MMLU notebook:
  - It groups by `subject` instead of `category`.
  - It has no `refers_to_options` filter.
  - It has no `lm-eval` install or check cell. A.1 was already checked against lm-eval on VNHSGE.
  - It uses only one model.

  It avoids `!` shell magics (it calls `subprocess`), like `dailyoracle_preprocess.ipynb`, so the same cells run locally for testing. Alternative: write a new script and a thin notebook. That would be more code to review for one run.
- **Data source, in order:**
  1. `My Drive/vnhsge.jsonl` if its sha256 is `e9faba66…`.
  2. Otherwise, rebuild: `git clone` VNHSGE, `git checkout 04c845d`, and run the embedded `convert_vnhsge`, then check the same hash.

  The run fails if neither gives that hash. This guarantees the scored file is the one the repo describes. Alternative: trust the Drive file. Its hash is unknown, and the connector cannot replace it (14 MB is over the limit).
- **Cache and report on Drive under `My Drive/prjML/vnhsge/`.** It holds `vnhsge__Qwen__Qwen2.5-0.5B.npz` (`scores`, `ids`, `model`, `seconds`) and `vnhsge_report_qwen2.5-0.5b.txt`, the analysis output written to a file as well as printed. If the cache exists, scoring is skipped, so a disconnected run resumes. The report text is small, so it is read back through the Drive connector and turned into `results/vnhsge_qwen2.5-0.5b.md`.
- **A smoke-test limit.** The environment variable `VN_LIMIT`, unset on Colab, scores only the first N records. With it, the whole notebook runs on this machine's 4 GB GPU in under a minute before the real run. Cache and report names get a `_limitN` suffix, so a test can never be mistaken for the real run.
- **Analysis.** Seeds and alphas are the same as in the MMLU notebook, so the two reports line up:
  - Accuracy for shifts 0–3 and for the shift average, with a 95% normal interval.
  - Position bias at shift 0: share predicted next to share correct.
  - Accuracy per subject.
  - Conformal on the shift-average probabilities with the file's own calibration/test split: plain and APS at alpha 0.1 and 0.05, giving `q_hat`, coverage, size and the empty-set fraction.
  - Five random 50/50 re-splits (plain score, seeds 0–4), giving the mean and SD of coverage and size.
  - Coverage and size per subject at alpha 0.1 (plain).
- **A.3 tables.** Download the four CSVs from `My Drive/cache_qwen05b/` with the Drive connector, byte for byte, into `results/`. They are already produced and only need recording.

- **A.4 harness.**
  - `notebooks/a4_speculative_check.ipynb` imports `speculative_decode` and `_chi_test` from the embedded repo snapshot. It does not copy or re-implement the algorithm.
  - Each model is wrapped as a callable that runs a real forward pass with `logits_to_keep=k` (k = 1 for the draft, gamma + 1 for the target). It returns a small row view that holds exactly those k rows and raises on any other row, so the module reads real model output only. Results are memoised by the token tuple with an LRU cache of 1,024 entries (about 1.2 GB) so repeated draft tokens do not rerun the target.
  - Both models run in **fp32**. The row after the prefix is then numerically the same in every forward pass, whatever token follows. The wrapper records the largest difference from the prefix-only distribution as evidence.
  - Tokenizers are checked to be identical. Seeds are fixed (`np.random.default_rng(0)`).
  - The control is i.i.d. sampling from q with the same N.
  - The full loop runs five Vietnamese prompts with gamma 4 and 40 new tokens each. It reports target calls, drafted, accepted and rejected, the module's acceptance rate a = accepted / (accepted + rejected), new tokens per target call, and the B.3 value (1 − a^(gamma+1)) / (1 − a). The two are not expected to match closely: the B.3 formula assumes an independent, constant a, and the last round is cut.
  - Environment switches for the smoke test: `A4_DEVICE=cpu` and `A4_N` (sample count). Output names get an `_nN` suffix unless N = 200,000.
  - Report: `My Drive/prjML/a4/a4_report.txt`, read back through the Drive connector into `results/`.

## Risks / Trade-offs

- [The Drive `vnhsge.jsonl` is older than the current converter] → The notebook rebuilds the file from the pinned commit. This adds about a minute (clone plus convert).
- [Colab gives a GPU other than T4, or none] → The notebook prints the device and stops on CPU. The scoring time scales with the GPU, but the figures do not depend on it beyond fp16 noise.
- [fp16 on T4 against fp32 locally differ slightly] → The smoke test only checks that the notebook runs, not the numbers. The real figures come from Colab.
- [Long prompts: 7 prompts over 1,024 tokens enlarge one batch] → `max_tokens=8192` caps padded tokens per batch, so the longest prompts run in small batches. This is the same setting as the MMLU run.
- [A.4 one-step check: a fp32 forward on the T4 is slower than fp16] → About 3,215 forwards of 19 tokens. That is still minutes, and fp32 removes the doubt that the prefix row drifts with the appended token.
- [A.4 memory: 3,215 cached two-row results would take about 3.9 GB] → The LRU cache holds 1,024 (about 1.2 GB). Rare tokens that come back after eviction are recomputed. This costs time, not correctness.
- [A.4 chi-square at a fixed seed can fail by chance about once in a thousand seeds] → Report the p-value as it is. The control must fail by a wide margin for the test to have power.
