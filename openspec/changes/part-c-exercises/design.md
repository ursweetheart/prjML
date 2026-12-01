# Design

## Context

- `report/sections/phan_b.tex` is the model for layout. It starts with `% !TeX root = ../phan_b_rieng.tex`, defines `\buoc` with `\providecommand`, uses `\section{...}` plus `\subsection*{B.n. ...}` with a `\label`, a `quote` block for the problem statement, `\paragraph{...}` headings, `\buoc{n}{...}` steps, a `nhanxet` remark, booktabs tables, and Vietnamese decimal commas (`0{,}8`).
- `report/phan_b_rieng.tex` is the standalone root (article, T5 fontenc, vietnamese babel, amsmath/amssymb/amsthm, booktabs, `dinhly`/`bode`/`nhanxet` environments). `pdflatex` is at `/usr/sbin/pdflatex`. The compiled PDF was committed for Part B (`239370d`).
- Formulas already proved in Part B, which C reuses:
  - B.3 (`phan_b.tex:237`): E[T] = (1 − a^(γ+1))/(1 − a), speedup E[T]/(γc + 1);
  - B.4 (`phan_b.tex:310`): MSE = Δ²/12, and the outlier remark at line 404 already says "(xem C.2)";
  - B.5 (`phan_b.tex:411`): KV = 2·n_layer·n_ctx·n_kv·d_head·b, and for MHA = 2·n_layer·n_ctx·d_model·b;
  - B.1: the ⌈(n+1)(1−α)⌉-th score gives coverage ≥ 1 − α.
- Repo code the remarks cite: `quantizer.quantize` (symmetric: `qmax = 2**(bits-1) - 1`, `scale = max|g| / qmax`, clamp to `[-qmax-1, qmax]`), `quantizer.packed_bytes` (counts 16-bit scales), `conformal.threshold` (k = ⌈(n+1)(1−α)⌉, inf if k > n) and `conformal.prediction_sets` (score ≤ q).
- Every number below was computed on 2026-12-02 with those functions (`uv run python`, a few seconds on CPU). They are the reference values for the write-up.

### Reference values

**C.1** (P = 7×10⁹, 32 layers, d = 4096, n_ctx = 4096, one sequence, MHA; KV per token at FP16 = 2·32·4096·2 B = 512 KiB)

| Precision | Weights | KV, same precision | Total, KV same | Total, KV FP16 | Sequences in 16 GiB, KV FP16 | Sequences, KV same |
|---|---|---|---|---|---|---|
| FP16 | 13.04 GiB (14.00 GB) | 2.000 GiB | 15.04 GiB | 15.04 GiB | 1 (1.48) | 1 (1.48) |
| INT8 | 6.52 GiB (7.00 GB) | 1.000 GiB | 7.52 GiB | 8.52 GiB | 4 (4.74) | 9 (9.48) |
| INT4 | 3.26 GiB (3.50 GB) | 0.500 GiB | 3.76 GiB | 5.26 GiB | 6 (6.37) | 25 (25.48) |

"Sequences" is ⌊(16 GiB − weights) / KV per sequence⌋, before activations and the CUDA context. In decimal units FP16 needs 14.00 + 2.15 = 16.15 GB, more than 16 GB. Group-64 scales at 16 bits (the `packed_bytes` convention) add 7×10⁹/64·2 B = 0.204 GiB to INT8 and INT4.

**C.2** (Δ = max|w|/7)

| | Δ | q | ŵ | e = w − ŵ | MSE | max \|e\| | Δ²/12 |
|---|---|---|---|---|---|---|---|
| whole vector | 2.4/7 = 0.342857 | (0, −1, 1, 7) | (0; −0.342857; 0.342857; 2.4) | (0.12; −0.157143; −0.032857; 0) | 0.010043 | 0.157143 | 0.009796 |
| 2.4 kept aside | 0.5/7 = 0.071429 | (2, −7, 4) | (0.142857; −0.5; 0.285714) | (−0.022857; 0; 0.024286) | 0.000371 over 3, **0.000278 over 4** | 0.024286 | 0.000425 |

Sum of squared errors: 0.040174 → 0.001112. MSE over the same 4 elements falls by about 36×.

**C.3** (a = 0.8, c = 0.05)

| γ | E[T] | cost γc + 1 | speedup |
|---|---|---|---|
| 2 | 2.4400 | 1.10 | 2.2182 |
| 4 | 3.3616 | 1.20 | 2.8013 |
| 8 | 4.3289 | 1.40 | 3.0921 |

Scan over γ = 1…15: 1.714, 2.218, 2.567, 2.801, 2.951, 3.040, 3.082, **3.092 (γ=8)**, 3.078, 3.047, …, 2.777. γ = 8 is the integer maximum.

**C.4** (illustrative, labelled as such): n = 20, α = 0.1, k = ⌈21·0.9⌉ = ⌈18.9⌉ = 19. Calibration scores, sorted: 0.05, 0.08, 0.12, 0.15, 0.18, 0.22, 0.25, 0.31, 0.35, 0.40, 0.44, 0.48, 0.53, 0.57, 0.61, 0.66, 0.72, 0.79, **0.84**, 0.93 → q̂ = 0.84. New question p̂ = (0.62; 0.25; 0.09; 0.04) → scores (0.38; 0.75; 0.91; 0.96) → set {A, B}. Checked with `threshold` and `prediction_sets`.

## Goals / Non-Goals

**Goals:**
- A grader can follow every number by hand, and each exercise points back to the Part B formula it uses.
- Each assumption the exercise leaves open is stated where it is used.
- C.4 can be redone in minutes once the instructor's scores arrive: only the score table, the new question's p̂, and the values read from them change.

**Non-Goals:**
- Exercises beyond what the statement asks, other than the two short additions decided below (sequences that fit, best γ).

## Decisions

1. **LaTeX only, no new Python.** The exercises are graded as hand calculations. The numbers were checked with existing code, and each remark tells the reader how to repeat the check (for example `quantize(torch.tensor([w]), bits=4, group_size=4)`). Alternative: a Colab notebook that recomputes everything. It was rejected because it adds a file to maintain for a one-off check. If one is ever added, it must target Colab (user's rule).
2. **GiB as the main unit, decimal GB given alongside.** Part B already uses MiB/GiB. "16 GB" is ambiguous, so the verdict is argued under both readings: 16.15 GB > 16 GB, and in GiB the 0.96 GiB left over is used up by the CUDA context and activations. Either way, FP16 does not serve in practice.
3. **Show both KV-cache cases in C.1.** The statement asks for KV cache "at FP16, INT8 and INT4", so the KV-at-same-precision column answers it literally. Weight-only quantization keeps KV at FP16, which is the realistic case and the one A.3 does.
4. **Add "sequences that fit" to C.1.** It turns "compare with a 16 GB GPU" into a concrete answer: 1, 4 and 6 sequences with KV at FP16.
5. **MHA, n_kv = n_head.** The statement gives no n_kv. 32 layers with d = 4096 is the LLaMA-7B shape, which is MHA. A remark notes that GQA divides the KV cache by n_head/n_kv (B.5).
6. **qmax = 7, range [−8, 7], as in `quantizer.py`.** A remark explains why the scale divides by 7 and not 8: with Δ = 2.4/8 = 0.3 the outlier would map to 8, which is clamped to 7, giving error 0.3.
7. **"Separating the outlier" means keeping 2.4 aside at high precision** (LLM.int8() style, as the B.4 remark at `phan_b.tex:404` describes). Putting it in its own group gives the same result (error 0), and the text says so. MSE is compared over the same 4 elements; the 3-element value is given too.
8. **C.3 cost model γc + 1**, identical to the B.3 remark. It assumes one target call verifying γ + 1 tokens costs the same as one decoding step. The text states this assumption.
9. **C.4 illustrative numbers, labelled twice**: in the paragraph heading and in the table caption ("số liệu minh họa, sẽ thay bằng số liệu thầy cung cấp"). The procedure section is written in symbols, so it stays valid when the numbers are replaced.
10. **No `\ref` to Part B labels.** `phan_c_rieng.tex` compiles on its own, so cross-references to `sec:b3` etc. would print "??". Plain text "(mục B.3)" is used instead.
11. **Root file**: copy `phan_b_rieng.tex` and change only the title and the `\input`. It keeps the same preamble so the main report can `\input` both sections.

## Risks / Trade-offs

- [The instructor reads "5% cost" differently, for example the draft cost not scaling with γ] → The cost model is stated explicitly. The table is three lines and can be redone in minutes.
- [The instructor expects decimal GB] → Both units are in the table, and the verdict is the same.
- [The illustrative C.4 numbers are mistaken for the real answer] → They are labelled in two places, and the matrix row says "chờ số liệu của thầy".
- [Vietnamese text breaks pdflatex (T5 encoding)] → Same preamble as Part B, which already compiles. The task checks the log for errors and undefined references.
- [Other members (Tùng: C.2, Bằng: C.4) duplicate the work] → Outside the repo. The summary at the end of apply reminds the user to tell them.
