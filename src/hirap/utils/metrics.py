"""Utility functions for HiRAP."""

import re
import string
from collections import Counter
from typing import List, Tuple


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_em(prediction: str, ground_truth: str) -> float:
    """Compute Exact Match score."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def compute_em_max(prediction: str, ground_truths: List[str]) -> float:
    """Compute max EM over multiple gold answers."""
    return max(compute_em(prediction, gt) for gt in ground_truths)


def compute_f1_max(prediction: str, ground_truths: List[str]) -> float:
    """Compute max F1 over multiple gold answers."""
    return max(compute_f1(prediction, gt) for gt in ground_truths)


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 score (used for uncertainty estimation)."""
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # Compute LCS
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs_length = dp[m][n]

    if lcs_length == 0:
        return 0.0

    precision = lcs_length / m
    recall = lcs_length / n
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def discretize_value(value: float, thresholds: Tuple[float, float] = (0.33, 0.66)) -> str:
    """Discretize a [0,1] value into bins: low, medium, high."""
    if value <= thresholds[0]:
        return "low"
    elif value <= thresholds[1]:
        return "medium"
    else:
        return "high"


def discretize_consistency(value: float) -> str:
    """Discretize consistency [-1, 1] into bins."""
    if value <= -0.3:
        return "contradictory"
    elif value <= 0.3:
        return "mixed"
    else:
        return "consistent"


def format_budget(remaining: int, total: int) -> str:
    """Format budget as fraction string."""
    return f"{remaining}/{total}"
