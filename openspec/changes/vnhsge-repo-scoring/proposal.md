# Proposal

## Why

To close Part A, the A.1 and A.2 figures for the Vietnamese benchmark must come from the repo code. The current VNHSGE figures, in the notes of the archived `conformal-and-speculative-decoding` change, came from a scoring function written inside the old Colab notebook, not from `scorer.py`. That function's prompt had no subject line and cut prompts at 1,024 tokens. The repo modules are verified only on MMLU (Tùng's run) and by their self-tests. One run of Qwen2.5-0.5B over `vnhsge.jsonl` through `scorer.py` and `conformal.py` gives figures the report can cite for the Vietnamese benchmark.

A.4 has the same gap. The real-model check in the archived notes (Qwen2.5-0.5B draft, 1.5B target: chi-square p = 0.436, acceptance 0.8285 = 1 − TV) came from a torch re-implementation of one step inside the old notebook (cell 53), not from `speculative.speculative_decode`. The repo module has passed only its self-test on toy models. Added on 2026-11-30 at the user's request, so that Part A closes on repo code alone.

## What Changes

- Add `notebooks/vnhsge_scorer.ipynb`, modelled on `notebooks/mmlu_scorer.ipynb`, for a Colab T4 runtime opened from VS Code:
  - It reads `vnhsge.jsonl` from the root of the user's Drive and checks its sha256. If the file is missing or different, it rebuilds the file from VNHSGE commit `04c845d` with `convert_vnhsge`.
  - It scores every question with Qwen2.5-0.5B under four cyclic option shifts and caches the log-probabilities on Drive.
  - It prints the A.1 figures (accuracy per shift and shift average with a 95% interval, position bias, accuracy per subject) and the A.2 figures (plain and APS at alpha 0.1 and 0.05 on the official split, five random re-splits, coverage and set size per subject).
- Record the printed output in `results/vnhsge_qwen2.5-0.5b.md`, next to the old notebook-scorer figures, and say why they differ.
- Copy the four A.3 per-layer error tables (`quant_error_int{4,8}_{sym,asym}.csv`) from Drive into `results/`.
- Add `notebooks/a4_speculative_check.ipynb` (Colab T4) that runs `speculative.speculative_decode` from the repo on the real pair Qwen2.5-0.5B (draft) and Qwen2.5-1.5B (target):
  - one-step check on the old notebook's prompt with N = 200,000: chi-square of the output token against the exact target distribution, a draft-only control, and the acceptance rate against 1 − TV(p, q);
  - a short full-loop run (gamma 4) reporting target calls, acceptance rate and new tokens per target call next to the B.3 formula.
- Record its output in `results/a4_speculative_qwen.md`, next to the old notebook's figures.
- Update rows A.1–A.4 of the local `docs/planning/requirements-matrix.md`.

Out of scope: scoring with other models (1.5B and 3B; the 1.5B model is used only as the A.4 target), Daily Oracle scoring, speed measurements (D.4), and any change to `scorer.py`, `conformal.py` or `speculative.py`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. This change runs existing code and records results, so no spec-level behaviour changes (`skip_specs: true`).

## Impact

- New files: `notebooks/vnhsge_scorer.ipynb`, `results/vnhsge_qwen2.5-0.5b.md`, and four `results/quant_error_*.csv` (about 20 KB each).
- On Drive: `My Drive/prjML/vnhsge/` holds the cache `vnhsge__Qwen__Qwen2.5-0.5B.npz` (15,827 × 4 × 4 float32, under 1 MB) and the printed report.
- New files for A.4: `notebooks/a4_speculative_check.ipynb`, `results/a4_speculative_qwen.md` and its raw report. On Drive: `My Drive/prjML/a4/`.
- About 13 minutes of T4 time for scoring (measured: 8.8) and about 10 minutes for A.4, run by the user.
- Downstream: D.3 and D.5 can reuse the cache for 0.5B. They still need two more models.
