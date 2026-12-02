"""D.1-D.5: McNemar test, difficulty, question tags, selective answering, ECE, paraphrase checks, speculative yield.

Spec: openspec/changes/vnhsge-three-models/specs/benchmark-analysis/spec.md
"""

import re

import numpy as np
from scipy.optimize import brentq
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


def diff_ci(correct_a, correct_b):
    """Accuracy difference a - b of two independent samples and its 95% normal-approximation half-width."""
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    return a.mean() - b.mean(), 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))


def ece(P, gold, bins=15):
    """Expected calibration error of the top option: |accuracy - mean confidence| per equal-width bin, weighted by bin share."""
    P = np.asarray(P)
    conf, right = P.max(1), P.argmax(1) == np.asarray(gold)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(right[b == i].mean() - conf[b == i].mean()) for i in np.unique(b)))


def paraphrase_problem(original, paraphrase, options=()):
    """Why a rewritten stem is unusable ('' when usable): empty, echoed prompt, CJK text, unchanged, length,
    leaked options, or an option's text that the original stem did not contain (the rewrite answered the question)."""
    norm = lambda t: " ".join(t.lower().split())
    words = lambda t: " ".join(re.findall(r"\w+", t.lower()))
    if not paraphrase.strip():
        return "empty"
    if "viết lại câu hỏi" in paraphrase.lower():
        return "echoes the prompt"
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", paraphrase):   # Qwen can drift into Chinese
        return "foreign script"
    if norm(paraphrase) == norm(original):
        return "unchanged"
    if not 0.5 <= len(paraphrase) / max(len(original), 1) <= 2.0:
        return "length"
    if re.search(r"(?m)^\s*[A-D][.)]\s|Đáp án|đáp án đúng", paraphrase):
        return "options or answer"
    if any(len(o) >= 3 and o in words(paraphrase) and o not in words(original) for o in map(words, options)):
        return "states an option"
    return ""


def folds(n, k=5, seed=0):
    """k disjoint, near-equal random index folds covering range(n)."""
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def fold_mean_sd(correct, k=5, seed=0):
    """Accuracy per fold -> (mean, sample SD), the 'mean ± SD over 5 folds' the assignment asks for."""
    acc = [np.asarray(correct)[f].mean() for f in folds(len(correct), k, seed)]
    return float(np.mean(acc)), float(np.std(acc, ddof=1))


def expected_tokens(a, gamma):
    """B.3: expected tokens per target call, (1 - a^(gamma+1)) / (1 - a); gamma + 1 when a = 1."""
    return gamma + 1.0 if a >= 1 else (1 - a ** (gamma + 1)) / (1 - a)


def implied_acceptance(tokens_per_call, gamma):
    """The acceptance rate a at which expected_tokens(a, gamma) equals a measured tokens-per-call value."""
    if not 1 <= tokens_per_call <= gamma + 1:
        raise ValueError(f"{tokens_per_call} tokens per call is outside [1, {gamma + 1}]")
    if tokens_per_call == gamma + 1:
        return 1.0
    return brentq(lambda a: expected_tokens(a, gamma) - tokens_per_call, 0.0, 1 - 1e-12)


def old_letter(pred, gold, k):
    """Among wrong answers under option shift k (k = 1..3), how often the chosen letter is the original answer letter.

    pred: chosen original option per question under shift k; gold: original answer. Shift k shows original option
    (i + k) % 4 at position i, so the old answer letter is position gold and the answer now sits at (gold - k) % 4.
    Returns (observed, expected, n_wrong): expected spreads each wrong answer over the wrong letters in proportion to
    how often the model picks each letter when wrong (its position bias), so a memorised letter shows observed > expected.
    """
    pred, gold = np.asarray(pred), np.asarray(gold)
    at = (pred - k) % 4                       # chosen letter
    cur = (gold - k) % 4                      # letter that now holds the answer
    wrong = at != cur
    share = np.bincount(at[wrong], minlength=4) / max(wrong.sum(), 1)
    expected = share[gold[wrong]] / (1 - share[cur[wrong]])
    return float((at[wrong] == gold[wrong]).sum()), float(expected.sum()), int(wrong.sum())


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

    # diff_ci: 0.8 vs 0.5 on 100 each; half-width 1.96 * sqrt(.16/100 + .25/100)
    d, h = diff_ci([1] * 80 + [0] * 20, [1] * 50 + [0] * 50)
    assert np.isclose(d, 0.3) and np.isclose(h, 1.96 * np.sqrt(0.0041))

    # ECE: perfectly calibrated 0.75 bin -> 0; always-wrong 0.9 bin -> 0.9; half/half mix -> weighted
    P75 = np.tile([0.75, 0.25 / 3, 0.25 / 3, 0.25 / 3], (4, 1))
    assert np.isclose(ece(P75, [0, 0, 0, 1]), 0.0)
    P90 = np.tile([0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3], (4, 1))
    assert np.isclose(ece(P90, [1, 1, 1, 1]), 0.9)
    assert np.isclose(ece(np.r_[P75, P90], [0, 0, 0, 1, 1, 1, 1, 1]), 0.45)
    assert np.isclose(ece(np.tile([1.0, 0, 0, 0], (2, 1)), [0, 0]), 0.0)  # confidence 1 lands in the last bin

    # paraphrase checks
    q = "Nguyên nhân chủ yếu dẫn đến sự sụp đổ của chế độ phong kiến là gì?"
    assert paraphrase_problem(q, "Đâu là lí do chính khiến chế độ phong kiến sụp đổ?") == ""
    assert paraphrase_problem(q, "  ") == "empty"
    assert paraphrase_problem("Phương pháp nghiên cứu di truyền độc đáo của Menđen gọi là :",
                              "Phương pháp nghiên cứu di truyền đặc biệt do Men德尔 开发被称为：") == "foreign script"
    assert paraphrase_problem(q, "Viết lại câu hỏi trắc nghiệm dưới đây bằng cách diễn đạt khác") == "echoes the prompt"
    assert paraphrase_problem(q, q.upper() + " ") == "unchanged"
    assert paraphrase_problem(q, "Vì sao?") == "length"
    assert paraphrase_problem(q, "Vì sao chế độ phong kiến sụp đổ?\nA. Do chiến tranh") == "options or answer"
    assert paraphrase_problem(q, "Lí do chính khiến chế độ phong kiến sụp đổ? Đáp án: C") == "options or answer"
    fs = folds(10, 5); assert sorted(np.concatenate(fs).tolist()) == list(range(10)) and all(len(f) == 2 for f in fs)
    m, sd = fold_mean_sd(np.array([1, 0] * 50)); assert abs(m - 0.5) < 1e-12 and sd >= 0
    q2, opts = "Dấu hiệu của vi phạm pháp luật là người vi phạm phải", ["có lỗi", "giàu có", "là nam", "trên 30 tuổi"]
    assert paraphrase_problem(q2, "Một dấu hiệu của vi phạm pháp luật là người vi phạm phải có lỗi.", opts) == "states an option"
    assert paraphrase_problem(q2, "Để xác định vi phạm pháp luật, người vi phạm cần thỏa dấu hiệu nào?", opts) == ""

    # speculative yield: C.3 values at a = 0.8, and the inverse
    assert [round(expected_tokens(0.8, g), 2) for g in (2, 4, 8)] == [2.44, 3.36, 4.33]
    assert expected_tokens(1.0, 4) == 5 and expected_tokens(0.0, 4) == 1
    assert np.isclose(implied_acceptance(expected_tokens(0.8, 4), 4), 0.8)
    assert implied_acceptance(5, 4) == 1.0 and np.isclose(implied_acceptance(1, 4), 0.0, atol=1e-9)
    try:
        implied_acceptance(5.5, 4)
        raise AssertionError("no error above gamma + 1")
    except ValueError:
        pass
    # old_letter: a model that always answers the memorised letter A (gold A) follows it on every wrong answer
    g = np.zeros(12, int)
    for k in (1, 2, 3):
        obs, exp, n = old_letter((0 + k) % 4 * np.ones(12, int), g, k)   # picks position 0 = original option k
        assert n == 12 and obs == 12 and np.isclose(exp, 12)            # bias is all on A, so expected is also 12
    # uniform wrong picks, no memory: observed equals expected in count
    rng = np.random.default_rng(0)
    gold4 = rng.integers(0, 4, 4000)
    pick = (gold4 + rng.integers(1, 4, 4000)) % 4        # always wrong, uniform over the three wrong options
    obs, exp, n = old_letter(pick, gold4, 1)
    assert n == 4000 and abs(obs - exp) < 3 * np.sqrt(exp)


if __name__ == "__main__":
    _self_test()
    print("analysis self-test passed")
