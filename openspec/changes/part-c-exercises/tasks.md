# Tasks

## 1. Skeleton

- [x] 1.1 Create `report/phan_c_rieng.tex` as a copy of `report/phan_b_rieng.tex` with only the title (`Phần C. Bài tập`) and the `\input{sections/phan_c}` changed. Create `report/sections/phan_c.tex` with the `% !TeX root = ../phan_c_rieng.tex` line, the `\providecommand{\buoc}` line from `phan_b.tex`, `\section{Bài tập}\label{sec:phan-c}`, a short paragraph saying each exercise reuses a Part B formula, and four empty `\subsection*{C.n. ...}` headings with labels `sec:c1`–`sec:c4`. Verify `cd report && pdflatex -interaction=nonstopmode phan_c_rieng.tex` exits 0

## 2. Exercises (layout of each: `quote` problem statement, assumptions, `\buoc` steps, `nhanxet` remark; values from design.md "Reference values"; decimal commas; no `\ref` to Part B labels, plain "mục B.n" instead)

- [x] 2.1 Write C.1: assumptions (P = 7×10⁹, MHA as in design decision 5, one sequence, GiB = 2³⁰ B); weight memory P·b; KV per token 2·32·4096·b, then ×4096, citing the B.5 formula; the table with both KV cases and decimal GB; the 16 GiB comparison with sequences that fit (1/4/6 at KV FP16) and the "16.15 GB > 16 GB" reading. Remarks: activations and CUDA context are left out; group-64 scale overhead 0.204 GiB (`packed_bytes`); GQA divides KV by n_head/n_kv. Verify every figure equals the design table
- [x] 2.2 Write C.2: Δ = max|w|/7 with the reason for 7 (design decision 6); the step-by-step rounding table for the whole vector, then with 2.4 kept aside (decision 7, noting that a separate group gives the same result); errors, MSE (4-element and 3-element), max |e|; comparison with Δ²/12 (mục B.4); the ~36× drop; a remark that `quantize(torch.tensor([w]), bits=4, group_size=4)` in `quantizer.py` gives the same q and ŵ. Verify every figure equals the design table
- [x] 2.3 Write C.3: recall E[T] and the γc + 1 cost model from mục B.3 with its assumption (decision 8); compute a^(γ+1), E[T], cost and speedup for γ = 2, 4, 8 in a table; a remark on diminishing returns, the scan showing γ = 8 is the integer optimum, and the A.4 measurement (a = 0.771, 3.08 tokens/call). Verify every figure equals the design table
- [x] 2.4 Write C.4: the procedure in symbols (sort, k = ⌈(n+1)(1−α)⌉ = 19, q̂ = s₍₁₉₎, set = {y : 1 − p̂(y) ≤ q̂} ⇔ p̂(y) ≥ 1 − q̂, link to the B.1 guarantee); then the worked example with the design's illustrative numbers, labelled "số liệu minh họa" in the paragraph heading and the table caption, ending in q̂ = 0.84 and set {A, B}; a remark that `conformal.threshold` and `prediction_sets` give the same result and that only the table changes when the instructor's scores arrive. Verify the label appears twice and the figures equal the design

## 3. Build and record

- [x] 3.1 Re-check the reference values with the existing modules in one short `uv run python -c` (seconds on CPU; no notebook, per the user's Colab rule): C.2 through `quantize`/`dequantize`, C.4 through `threshold`/`prediction_sets`, C.1 and C.3 by arithmetic. Verify the output matches design.md
- [x] 3.2 Compile `report/phan_c_rieng.tex` twice with `pdflatex -interaction=nonstopmode`. Verify exit 0, no `Undefined reference`, no `!` errors in the log, and that the PDF opens with four subsections (check with `pdftotext report/phan_c_rieng.pdf - | grep -c '^C\.[1-4]\.'` or by reading the PDF)
- [x] 3.3 Update rows C.1–C.4 of `docs/planning/requirements-matrix.md`: evidence `report/sections/phan_c.tex` (+ PDF) with the headline answers (C.1: FP16 does not fit in practice, INT8/INT4 fit with 4/6 sequences; C.2: MSE 0.0100 → 0.00028; C.3: 2.22×/2.80×/3.09×; C.4: procedure done, numbers illustrative), status "Có bằng chứng" for C.1–C.3 and "Một phần, chờ số liệu của thầy" for C.4, and update the "Cập nhật ngày" line. Verify the four rows render as a valid markdown table (same column count as the header)

## Workflow follow-up

- Commit `report/sections/phan_c.tex`, `report/phan_c_rieng.tex` and `report/phan_c_rieng.pdf` when the user asks (do not commit `.aux`/`.log`).
- Tell Tùng (C.2) and Bằng (C.4) that Part C is written; ask the instructor for the 20 scores and the new question's p̂, then replace the C.4 table.
- Archive the change after review.
