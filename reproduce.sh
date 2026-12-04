#!/usr/bin/env bash
# Rebuild every dataset and run every CPU check. GPU work is done by the Colab notebooks listed at the end.
# Usage: bash reproduce.sh            (needs uv, git, curl; downloads about 1.3 GB on the first run)
set -euo pipefail
cd "$(dirname "$0")"
run() { echo "+ $*"; "$@"; }

# 1. Data (D.1), pinned sources; each converter checks itself and prints its counts
[ -d data/raw/VNHSGE/.git ] || {
  run git init -q data/raw/VNHSGE
  run git -C data/raw/VNHSGE remote add origin https://github.com/Xdao85/VNHSGE.git
  run git -C data/raw/VNHSGE fetch -q --depth 1 origin 04c845dccd5bf7b619e1e6b3ddae4d53c1264620
  run git -C data/raw/VNHSGE checkout -q FETCH_HEAD
}
run uv run python -m machinelearningproject.convert_vnhsge
mkdir -p data/raw/mmlu data/raw/dailyoracle
[ -f data/raw/mmlu/data.tar ] || run curl -sL -o data/raw/mmlu/data.tar https://people.eecs.berkeley.edu/~hendrycks/data.tar
run uv run python -m machinelearningproject.convert_mmlu
DO=data/raw/dailyoracle/mc_questions_2020-01-01_2026-07-18.csv
[ -f "$DO" ] || run curl -sL -o "$DO" \
  https://huggingface.co/datasets/agentic-learning-ai-lab/daily-oracle/resolve/455b35b2a2415034b05ef91e56c80191fef4a737/mc_questions_2020-01-01_2026-07-18.csv
run uv run python -m machinelearningproject.convert_dailyoracle
echo "expected sha256: vnhsge e9faba66..., dailyoracle 6cb5d341..."
sha256sum data/processed/vnhsge.jsonl data/processed/dailyoracle.jsonl

# 2. Part A self-tests (CPU, no data files; the speculative one takes about a minute)
for m in scorer conformal quantizer speculative analysis; do
  run uv run python -c "from machinelearningproject.$m import _self_test; _self_test(); print('$m ok')"
done

# 3. Mean ± SD over 5 folds from the score caches (needs the caches below in data/processed/; skips D.4 if absent)
[ -f data/processed/cache/vnhsge__Qwen__Qwen2.5-3B.npz ] && run uv run python -m machinelearningproject.five_folds

# 4. GPU runs: open each notebook in Colab or Kaggle (T4), Run all; outputs land in My Drive/prjML/ or the Kaggle Output tab
cat <<'EOF'
GPU notebooks (Colab or Kaggle, T4), in order; copy each report into results/ and the caches into data/processed/:
  notebooks/ai_scorer.ipynb             A.1-A.3 on Qwen2.5-0.5B      -> results/vnhsge_qwen2.5-0.5b.md, quant_error_*.csv
  notebooks/a4_speculative_check.ipynb  A.4 on Qwen 0.5B/1.5B         -> results/a4_report_qwen.txt
  notebooks/mmlu_scorer.ipynb           MMLU, three models            -> results/mmlu_report_3models.txt
  notebooks/vnhsge_three_models.ipynb   D.1, D.3, D.5 (~75 min)       -> results/vnhsge_report_3models.txt, vnhsge_difficulty.csv
  notebooks/d2_contamination.ipynb      D.2 (~45 min; needs the D.3 caches on Drive) -> results/d2_report_kaggle.txt
  notebooks/d4_deployment.ipynb         D.4 (~80 min)                 -> results/d4_report_kaggle.txt, d4_spec_runs.csv
Report: cd report && pdflatex main.tex && pdflatex main.tex
EOF
