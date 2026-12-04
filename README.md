# Topic 12: guaranteed evaluation, quantization and efficient inference on Vietnamese exams

Machine Learning big assignment, class QT02, Group 4. See `docs/planning/machine_learning_project_proposal_topic_12.md` and `docs/planning/project_plan_one_week.md`.

## Project layout

| Path | What is there |
|---|---|
| `src/machinelearningproject/` | All code: dataset converters, scorer (A.1), conformal (A.2), quantizer (A.3), speculative decoding (A.4), tiny Transformer |
| `notebooks/` | Colab notebooks; each embeds a snapshot of `src/` and reads/writes `My Drive/prjML/` |
| `results/` | Recorded outputs of every run (tables in `.md`, raw reports in `.txt`, per-layer CSVs) |
| `docs/` | Datasheets (`datasheet_*.md`), model card (`model_card_qwen2.5.md`); `assignment/` the task statement; `planning/` proposal, plans, requirement matrix; `notes/` study notes |
| `openspec/` | Specs (`specs/`) and changes (`changes/`, finished ones in `changes/archive/`) |
| `data/` | Raw and processed data, git-ignored; rebuilt by the commands below |
| `report/` | LaTeX report: `main.tex` (all parts, 34 pages), `phan_b_rieng.tex` and `phan_c_rieng.tex` (Parts B and C alone); bodies in `sections/` |

## Data

The benchmark is built from VNHSGE (Dao et al., 2023, arXiv 2305.12199). The raw data is not redistributed here; `data/` is git-ignored.

```bash
git clone --depth 1 https://github.com/Xdao85/VNHSGE.git data/raw/VNHSGE
uv run python -m machinelearningproject.convert_vnhsge
```

This writes `data/processed/vnhsge.jsonl` (one question per line, with a calibration/test split) and `data/processed/vnhsge_dropped.jsonl` (every skipped item with its reason). The output is identical on every run for the same clone.

### English benchmark (MMLU)

The English benchmark is the MMLU test set (Hendrycks et al., 2021, ICLR; MIT license). It uses only the standard library:

```bash
mkdir -p data/raw/mmlu
curl -L -o data/raw/mmlu/data.tar https://people.eecs.berkeley.edu/~hendrycks/data.tar
python -m machinelearningproject.convert_mmlu      # or: uv run python -m ...
```

This writes `data/processed/mmlu.jsonl` and `data/processed/mmlu_dropped.jsonl`. The CSV files are read from the archive directly. Records follow the VNHSGE schema, plus three fields: `language` (`en`), `category` (stem, humanities, social_sciences, other) and `refers_to_options`. Preprocessing:

- NFC Unicode and trimmed whitespace;
- drop questions whose options name other options by letter ("Both A and B", "neither (a) nor (b)"), because a cyclic option shift makes them point at the wrong options (97);
- keep "All/None of the above" questions, whose meaning survives a shift, but set `refers_to_options` so the position-bias analysis can leave them out (558);
- drop questions with two identical options (14) and duplicate questions (105, first copy kept);
- split calibration/test 50/50 stratified by subject, seed 0.

Result: 13,826 questions in 57 subjects (calibration 6,901, test 6,925; 46 to 767 test questions per subject). The output is identical on every run for the same archive (its sha256 is printed). `year` is `unknown (≤2020)`: MMLU was published in 2020, before the cutoff of every model we use, so it sits on the pre-cutoff side of the contamination check.

The scorer picks the prompt from `language`: English records get lm-eval's MMLU template (`The following are multiple choice questions (with answers) about <subject>. ... Answer:`); records without the field are Vietnamese, as before. Check it against lm-eval with `uv run python -m machinelearningproject.check_scorer --data mmlu`.

### Dated English benchmark (Daily Oracle), for the contamination check

VNHSGE and MMLU are both older than every model we use. Daily Oracle (Dai et al., ICML 2025; CC-BY-4.0) dates each four-option question by the news article it was written from (2020-01-01 to 2026-07-18), so one file has questions on both sides of a model's training cutoff. The download is pinned to one revision:

```bash
mkdir -p data/raw/dailyoracle
curl -L -o data/raw/dailyoracle/mc_questions_2020-01-01_2026-07-18.csv \
  https://huggingface.co/datasets/agentic-learning-ai-lab/daily-oracle/resolve/455b35b2a2415034b05ef91e56c80191fef4a737/mc_questions_2020-01-01_2026-07-18.csv
uv run python -m machinelearningproject.convert_dailyoracle
```

This writes `data/processed/dailyoracle.jsonl` (18,555 questions, the MMLU fields plus `date`) and `dailyoracle_dropped.jsonl` (2 rows). The split is calibration/test 50/50 within each (category, month). The output is byte-identical on every run.

On Colab, open `notebooks/dailyoracle_preprocess.ipynb` (also on Drive as `My Drive/prjML/dailyoracle_preprocess.ipynb`). It needs only a CPU runtime. It reads the raw file from `My Drive/prjML/dailyoracle/raw/` (the CSV, or `.csv.gz`; if neither is there, it downloads the pinned revision), checks its sha256, runs the same conversion, and writes both JSONL files to `My Drive/prjML/dailyoracle/`.

For D.2, compare questions dated 2024-09-19 to 2025-06-30 with an equally long window before the cutoff. Leave out questions from 2025-07-01 on, because they were made by a different generator. See `docs/datasheet_dailyoracle.md`.

## Tiny Transformer

A character-level decoder-only Transformer pair (target and draft), written from scratch in `src/machinelearningproject/tiny_transformer.py`. It is the test bed for the quantizer and speculative decoding; it does not answer exam questions.

The training text is Truyện Kiều (public domain), taken from Vietnamese Wikisource; `data/` is git-ignored, so rebuild the file once:

```bash
curl -sG -A "machineLearningProject-coursework/1.0 (curl)" "https://vi.wikisource.org/w/index.php" --data-urlencode "title=Truyện Kiều" --data-urlencode "action=raw" \
  | python3 -c "import re,sys,unicodedata as u;t=sys.stdin.read().split('<poem>')[1].split('</poem>')[0];print('\n'.join(l for l in (u.normalize('NFC',re.sub(r'\{\{số\|\d+\}\}','',x)).strip() for x in t.split('\n')) if l))" \
  > data/raw/truyen_kieu.txt
uv run python -m machinelearningproject.train_tiny
```

Source and terms: the poem (Nguyễn Du, died 1820) is in the public domain. The command makes one scripted request, not a crawl. Wikisource's robots.txt (read 2026-12-03) disallows `/w/` for crawlers; scripted access falls under the Wikimedia User-Agent policy instead, so the command sends a descriptive `User-Agent`. Re-running it gives a byte-identical file.

This trains both models (about 2 minutes on a GPU, longer on CPU) and writes `target.pt`, `draft.pt` and `vocab.json` to `data/processed/tiny/`. Use `--steps N` to change the number of steps and `--models draft` to train one model. Load a model with `load_model(path)` and the vocabulary with `Tokenizer.load(path)`.

## Scorer check

`src/machinelearningproject/scorer.py` returns, for each benchmark question, the log-probability of the answer letters A–D from a Hugging Face causal language model (renormalised over the four letters), with four cyclic option shifts to measure position bias. This command checks it against `lm-eval` on 100 test questions:

```bash
uv run python -m machinelearningproject.check_scorer
```

It downloads `Qwen/Qwen2.5-0.5B` (about 1 GB), prints both accuracies, the accuracy per option shift and the position bias, and exits 0 when the accuracies differ by at most 0.01. It needs `data/processed/vnhsge.jsonl` (see Data) and runs in about one minute on a 4 GB GPU.

## Quantizer check

`src/machinelearningproject/quantizer.py` quantizes weight matrices group-wise to 8 or 4 bits, symmetric or asymmetric, and `quantize_model` does it for every linear layer of a model. This command applies it to the trained tiny models (see Tiny Transformer above) and prints the per-layer error and the validation loss at FP32, INT8 and INT4:

```bash
uv run python -m machinelearningproject.check_quantizer
```

It needs `data/processed/tiny/` and the Truyện Kiều text, runs in about 15 seconds on a CPU and exits 0 when INT8 changes the loss less than INT4 does.

## Conformal prediction and speculative decoding

- `src/machinelearningproject/conformal.py` (A.2): split conformal prediction on an `(N, 4)` array of option probabilities, with the plain score `1 - p` and randomized APS.
- `src/machinelearningproject/speculative.py` (A.4): speculative decoding over two models that share a vocabulary, with accept/reject counts. It has no KV cache, so it checks correctness and is not a speed measurement.

Each module checks itself, on the CPU and with no data files:

```bash
uv run python -c "from machinelearningproject.conformal import _self_test; _self_test()"
uv run python -c "from machinelearningproject.speculative import _self_test; _self_test()"
```

The speculative check draws 60,000 samples three times, so expect it to take a minute or more.

`notebooks/ai_scorer.ipynb` is the Colab notebook with its saved outputs: the scorer over all questions with four option shifts, conformal sets and coverage, the A.3 error on Qwen2.5-0.5B, and the A.4 checks on toy and real models. It needs a GPU, the data file on Google Drive and the repo cloned into `/content/project`.

## Part D on Colab or Kaggle

Every GPU run is a notebook for a T4 on Colab or Kaggle (Accelerator GPU T4, Internet on). Each one embeds a snapshot of `src/`, checks the data hash, and caches its outputs in `My Drive/prjML/` (Colab) or the Output tab (Kaggle), so a rerun on Colab after a disconnect continues where it stopped. D.2 and D.4 ran on Kaggle on 2 December 2026; their executed copies are `notebooks/d2_contamination_kaggle_run.ipynb` and `notebooks/d4_deployment.ipynb`, and the results are in `results/d2_contamination.md` and `results/d4_deployment.md`.

| Notebook | Part | Time | Report on Drive |
|---|---|---|---|
| `vnhsge_three_models.ipynb` | D.1 difficulty, D.3, D.5 | ~75 min | `prjML/vnhsge/vnhsge_report_3models.txt` |
| `d2_contamination.ipynb` | D.2: Daily Oracle before/after the cutoff, option permutations (from the D.3 caches), 300 paraphrased stems | ~30 min | `prjML/d2/d2_report.txt` |
| `d4_deployment.ipynb` | D.4: FP16 / bitsandbytes INT8, NF4 / A.3 INT8, INT4 on 3,000 questions; speculative decoding (3B-Instruct target, 0.5B-Instruct draft) on 30 Mathematics questions | ~60 min | `prjML/d4/d4_report.txt` |

The analysis helpers they use (McNemar, ECE, paraphrase checks, the B.3 yield and its inverse) are in `analysis.py`: `uv run python -m machinelearningproject.analysis` runs its self-test.

## Reproduce everything

`bash reproduce.sh` downloads the pinned data, rebuilds the three JSONL files, prints their hashes and runs every self-test on the CPU. At the end it prints the order of the Colab notebooks. `uv run python -m machinelearningproject.five_folds` turns the saved score caches into the mean ± SD over 5 folds that the assignment asks for (`results/five_folds.txt`). The report builds with `cd report && pdflatex main.tex && pdflatex main.tex`.
