"""Mean ± SD over 5 random folds (seed 0) for the headline D.3 and D.4 numbers, from the saved caches (CPU, seconds).

Scoring is greedy and deterministic, so rerunning gives the same numbers; the folds show sampling variability instead.
Run: uv run python -m machinelearningproject.five_folds   -> results/five_folds.txt
"""
import csv
import json
import os

import numpy as np

from . import analysis as an

CACHE, D4 = "data/processed/cache", "data/processed/kaggle_d4/prjML/d4"
MODELS = ("0.5B", "1.5B", "3B")


def main():
    gold = {r["id"]: "ABCD".index(r["answer"]) for r in map(json.loads, open("data/processed/vnhsge.jsonl", encoding="utf-8"))}
    out = ["Mean ± SD over 5 random folds (seed 0)"]
    say = lambda s: (print(s), out.append(s))
    say("D.3 VNHSGE accuracy, shift average (15,827 questions, about 3,165 per fold)")
    for m in MODELS:
        z = np.load(f"{CACHE}/vnhsge__Qwen__Qwen2.5-{m}.npz")
        ok = np.exp(z["scores"]).mean(1).argmax(-1) == np.array([gold[i] for i in z["ids"]])
        say(f"  {m:5} {ok.mean():.4f}; folds {'{:.4f} ± {:.4f}'.format(*an.fold_mean_sd(ok))}")
    if os.path.isdir(D4):
        say("D.4 accuracy, original option order (3,000 questions, 600 per fold)")
        for m in MODELS[1:]:
            for cfg in ("fp16", "int8-bnb", "nf4-bnb", "int8-a3", "int4-a3"):
                z = np.load(f"{D4}/quant__Qwen__Qwen2.5-{m}__{cfg}.npz")
                ok = z["scores"].argmax(-1) == np.array([gold[i] for i in z["ids"]])
                say(f"  {m:5} {cfg:9} {'{:.4f} ± {:.4f}'.format(*an.fold_mean_sd(ok))}")
        rows = list(csv.DictReader(open("results/d4_spec_runs.csv")))
        say("D.4 speculative speedup, total target time / total speculative time per fold (30 questions, 6 per fold)")
        for g in (2, 4, 8):
            sp = [sum(float(rows[i]["t_target"]) for i in f) / sum(float(rows[i][f"t_g{g}"]) for i in f)
                  for f in an.folds(len(rows))]
            say(f"  gamma {g}: {np.mean(sp):.3f} ± {np.std(sp, ddof=1):.3f}")
    with open("results/five_folds.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
