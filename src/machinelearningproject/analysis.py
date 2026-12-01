"""D.1, D.3, D.5: paired McNemar test, empirical difficulty, question-type tags, selective answering by set size.

Spec: openspec/changes/vnhsge-three-models/specs/benchmark-analysis/spec.md
"""

import re

import numpy as np
from scipy.stats import binomtest

# stems that ask for the false or excluded option; a lower-case "không" alone is an ordinary word, so it is not matched
_NEGATED = re.compile(
    r"(?i:không đúng|không phải là|là sai|\bsai\s*[?:.]|ngoại trừ|not true|not correct|incorrect)"
    r"|\bKHÔNG\b|\bSAI\b|\bNOT\b|\bEXCEPT\b"
)


def mcnemar(correct_a, correct_b):
    """n10 (only A right), n01 (only B right) and the exact two-sided binomial p-value; p = 1 with no disagreement."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    if a.shape != b.shape:
        raise ValueError(f"length mismatch: {a.shape} vs {b.shape}")
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else binomtest(n10, n10 + n01, 0.5).pvalue
    return n10, n01, p


def difficulty(correct):
    """correct: (N, R) outcomes. Returns the share correct per question and its level (easy >= 0.75, hard <= 0.25)."""
    share = np.asarray(correct, bool).mean(1)
    level = np.where(share >= 0.75, "easy", np.where(share <= 0.25, "hard", "medium"))
    return share, level


def question_tags(record):
    """formula: a `$` in the question or an option; negated: the stem asks for the false or excluded option."""
    text = record["question"] + "".join(record[f"option_{c}"] for c in "abcd")
    return {"formula": "$" in text, "negated": bool(_NEGATED.search(record["question"]))}


def selective(P, sets, gold, k):
    """Answer the top option when 1 <= |set| <= k, else decline; baseline: same count chosen by max probability."""
    P, sets, gold = np.asarray(P), np.asarray(sets, bool), np.asarray(gold)
    size = sets.sum(1)
    answered = (size >= 1) & (size <= k)
    right = P.argmax(1) == gold
    m = int(answered.sum())
    top = np.argsort(-P.max(1), kind="stable")[:m]
    return {
        "answered": m,
        "answer_rate": m / len(P),
        "accuracy": right[answered].mean() if m else float("nan"),
        "baseline_accuracy": right[top].mean() if m else float("nan"),
    }


def _self_test():
    # McNemar: all six disagreements one way; balanced; the MMLU 0.5B vs 1.5B line; none; length mismatch
    a, b = np.zeros(10, bool), np.zeros(10, bool)
    b[:6] = True
    assert mcnemar(a, b) == (0, 6, 0.03125)
    assert mcnemar([1] * 5 + [0] * 5, [0] * 5 + [1] * 5)[2] == 1.0
    a = np.r_[np.ones(1149), np.zeros(2816)]
    assert f"{mcnemar(a, 1 - a)[2]:.3g}" == "4.47e-159"
    assert mcnemar([1, 0, 1], [1, 0, 1]) == (0, 0, 1.0)
    try:
        mcnemar([1, 0], [1])
        raise AssertionError("no error on a length mismatch")
    except ValueError:
        pass

    # difficulty: 9, 6 and 3 correct out of 12
    share, level = difficulty([[1] * 9 + [0] * 3, [1] * 6 + [0] * 6, [1] * 3 + [0] * 9])
    assert np.allclose(share, [0.75, 0.5, 0.25]) and level.tolist() == ["easy", "medium", "hard"]

    # tags
    rec = lambda q, opts=("a", "b", "c", "d"): {"question": q, **{f"option_{c}": o for c, o in zip("abcd", opts)}}
    assert question_tags(rec("Phát biểu nào sau đây không đúng về amino axit?"))["negated"]
    assert question_tags(rec("Phát biểu nào sau đây sai?"))["negated"]
    assert not question_tags(rec("Ở cừu, kiểu gen aa quy định không sừng. Phát biểu nào sau đây đúng?"))["negated"]
    assert question_tags(rec("Giá trị nhỏ nhất là", ("$x^2 + 1$", "1", "2", "3")))["formula"]
    assert not question_tags(rec("Thủ đô của Việt Nam là"))["formula"]

    # selective answering: set sizes 1, 1, 2, 0; top option right only for the first question
    P = np.array([[0.7, 0.1, 0.1, 0.1], [0.6, 0.2, 0.1, 0.1], [0.4, 0.4, 0.1, 0.1], [0.3, 0.3, 0.2, 0.2]])
    sets = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]], bool)
    gold = np.array([0, 1, 1, 1])
    r = selective(P, sets, gold, 1)
    assert r["answered"] == 2 and r["answer_rate"] == 0.5 and r["accuracy"] == 0.5
    assert r["baseline_accuracy"] == 0.5  # the two largest max-probabilities are questions 1 and 2
    assert selective(P, sets, gold, 2)["answered"] == 3  # the empty set is still declined
    r = selective(P, np.zeros((4, 4), bool), gold, 1)
    assert r["answer_rate"] == 0 and np.isnan(r["accuracy"]) and np.isnan(r["baseline_accuracy"])


if __name__ == "__main__":
    _self_test()
    print("analysis self-test passed")
