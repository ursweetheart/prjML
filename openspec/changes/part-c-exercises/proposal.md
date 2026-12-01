# Proposal

## Why

Part C (exercises, 15 points) is the only part of Topic 12 with nothing in the repo: no LaTeX, no notebook, and rows C.1–C.4 of `docs/planning/requirements-matrix.md` read "Chưa làm". Parts A and B are done, and B already proves the formulas C needs (B.3 for C.3, B.4 for C.2, B.5 for C.1, B.1 for C.4). The answers were worked out and checked against the repo code (`quantizer.quantize`, `conformal.threshold`) during the explore session on 2026-12-02. This change writes them up.

## What Changes

- Add `report/sections/phan_c.tex` with the solutions to C.1–C.4, in the same layout as `report/sections/phan_b.tex`: problem statement, notation and assumptions, numbered steps, then a remark that ties the result to the Part B formula and to the repo code.
  - **C.1**: weight memory and KV cache of a 7×10⁹-parameter model (32 layers, d_model 4096, context 4096, one sequence, MHA) at FP16, INT8 and INT4, in GiB. Both cases are shown: KV cache kept at FP16 (weight-only quantization, as in A.3) and KV cache at the same precision as the weights. The comparison with a 16 GB GPU is made under both readings of "GB" and as the number of 4,096-token sequences that fit.
  - **C.2**: 4-bit symmetric quantization by hand with Δ = max|w|/7, matching `quantizer.py`. The vector is quantized as a whole, then again with the outlier 2.4 kept aside. Per-element errors, MSE, max |error|, and a comparison with Δ²/12 from B.4 are given for both.
  - **C.3**: E[T] and the theoretical speedup E[T]/(0.05γ + 1) for γ ∈ {2, 4, 8} at a = 0.8, plus the remark that γ = 8 is the best integer γ.
  - **C.4**: the general procedure (k = ⌈(n+1)(1−α)⌉ = 19, so q̂ is the 19th-smallest score; the set keeps options with 1 − p̂ ≤ q̂), worked through on 20 scores and one new question that are clearly labelled as illustrative until the instructor's data arrives.
- Add `report/phan_c_rieng.tex`, a root file modelled on `report/phan_b_rieng.tex`, and commit its compiled `report/phan_c_rieng.pdf`, as was done for Part B.
- Update rows C.1–C.4 of `docs/planning/requirements-matrix.md` (a local, untracked file) to point at the new section. C.4 is marked as waiting for the instructor's scores.

Out of scope: any new Python code or notebook (the user asked for none, and any future notebook must target Colab), changes to Part B, and the instructor's real C.4 data.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None. This change writes report text only, so no spec-level behaviour changes (`skip_specs: true`).

## Impact

- New files: `report/sections/phan_c.tex`, `report/phan_c_rieng.tex`, `report/phan_c_rieng.pdf`.
- Edited local file: `docs/planning/requirements-matrix.md` (rows C.1–C.4).
- Local work is light: one `pdflatex` run (seconds) and a seconds-long number check with the existing modules. Nothing heavy runs on the user's machine.
