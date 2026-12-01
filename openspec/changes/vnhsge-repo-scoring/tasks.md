# Tasks

## 1. Notebook

- [x] 1.1 Create `notebooks/vnhsge_scorer.ipynb` with these cells:
  - mount Drive;
  - embed `src/` and `pyproject.toml` as a base64 zip;
  - data: Drive `vnhsge.jsonl` if its sha256 is `e9faba66…`, else clone VNHSGE at `04c845d` and run `convert_vnhsge`; stop unless the hash matches;
  - scoring: Qwen2.5-0.5B, fp16, `batch_size=16`, `max_tokens=8192`, shifts 0–3, cache `.npz` in `My Drive/prjML/vnhsge/`, skipped if present; stop on CPU;
  - analysis per design, also written to `vnhsge_report_qwen2.5-0.5b.txt`;
  - `VN_LIMIT` smoke-test switch with `_limitN` file names.

  Verify the notebook parses as JSON and its snapshot is byte-identical to `src/`
- [x] 1.2 Smoke-test on this machine: run the cells in order with `VN_LIMIT=300` and a scratch Drive folder, once with a matching `vnhsge.jsonl` in it and once without, to exercise the rebuild path. Verify both runs finish, the rebuild gives sha256 `e9faba66…`, the report has every section from the design, and the output files carry the `_limit300` suffix
- [x] 1.3 Upload the notebook to `My Drive/prjML/` and create `My Drive/prjML/vnhsge/`; verify both are listed on Drive

## 2. Colab run (user)

- [x] 2.1 The user opens the notebook in VS Code, selects the Colab kernel on a T4 runtime, and runs all cells. Verify that `My Drive/prjML/vnhsge/` holds `vnhsge__Qwen__Qwen2.5-0.5B.npz` and `vnhsge_report_qwen2.5-0.5b.txt` with no `_limit` suffix, and that the report's header shows 15,827 records and a CUDA device

## 3. Record results

- [x] 3.1 Read the report from Drive and write `results/vnhsge_qwen2.5-0.5b.md`. It holds the A.1 and A.2 tables, the run's device and time, and a comparison with the old notebook-scorer figures (0.406 shift-average accuracy; coverage 0.899, size 3.103 at alpha 0.1 plain), with the prompt difference as the stated reason. Keep the raw report as `results/vnhsge_report_qwen2.5-0.5b.txt`. Verify every number in the `.md` appears in the raw report
- [x] 3.2 Download `quant_error_int4_asym.csv`, `quant_error_int4_sym.csv`, `quant_error_int8_asym.csv` and `quant_error_int8_sym.csv` from `My Drive/cache_qwen05b/` into `results/`; verify each file's byte size equals the size listed on Drive (19,741 / 19,739 / 20,120 / 20,130)
- [x] 3.3 Update rows A.1–A.4 of `docs/planning/requirements-matrix.md` (a local, untracked file) to point at the evidence:
  - A.1 and A.2: `results/vnhsge_qwen2.5-0.5b.md` and the MMLU run;
  - A.3: `results/quant_error_*.csv`;
  - A.4: the self-tests and the notes of the archived change.

  Verify each cited file exists

## 4. A.4 on the real pair (added 2026-11-30)

- [x] 4.1 Create `notebooks/a4_speculative_check.ipynb` per design (mount Drive; embedded snapshot; load Qwen2.5-0.5B and 1.5B in fp32, check that the tokenizers are equal; row-view callables with an LRU cache; one-step check through `speculative_decode` with N = 200,000, chi-square via `_chi_test`, control, acceptance against 1 − TV; full loop on five prompts with gamma 4 and 40 tokens; report to `My Drive/prjML/a4/`; `A4_DEVICE` and `A4_N` switches). Verify that the notebook parses, every code cell parses, and the snapshot is byte-identical to `src/`
- [x] 4.2 Smoke-test on this machine with `A4_DEVICE=cpu A4_N=500` and a scratch Drive folder. Verify that the run finishes, the report has every section, the prefix-row difference is under 1e-5, and the output names carry `_n500`
- [x] 4.3 Upload the notebook to `My Drive/prjML/` and create `My Drive/prjML/a4/`; verify both are listed
- [x] 4.4 The user runs it on a Colab T4 from VS Code. Verify that `My Drive/prjML/a4/a4_report.txt` exists with no suffix and shows N = 200,000 and a CUDA device
- [x] 4.5 Write `results/a4_speculative_qwen.md` from the report, with a comparison to the old notebook figures, and keep the raw report as `results/a4_report_qwen.txt`. Update the A.4 row of the requirement matrix and the A.4 line of `bao_cao_tien_do_2026-11-30.md`. Verify every number in the `.md` appears in the raw report

## Workflow follow-up

- Commit and push to `Tuan` when the user asks.
- Archive the change after review.
