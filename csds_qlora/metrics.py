"""Text overlap and diagnostic metrics for Chinese summaries."""
from collections import Counter
import math
import re


def chars(text):
    return list(re.sub(r"\s+", "", text))


def ngrams(seq, n):
    return list(zip(*(seq[i:] for i in range(n)))) if len(seq) >= n else []


def overlap_f1(seq1, seq2):
    if not seq1 or not seq2:
        return 0.0
    intersect = sum((Counter(seq1) & Counter(seq2)).values())
    return 2 * intersect / (len(seq1) + len(seq2))


def lcs_len(a, b):
    if len(b) > len(a):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, 1):
            curr.append(prev[j - 1] + 1 if x == y else max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_scores(pred_seq, ref_seq, prefix):
    denom = len(pred_seq) + len(ref_seq)
    return {
        f"{prefix}rouge1_f1": 100 * overlap_f1(pred_seq, ref_seq),
        f"{prefix}rouge2_f1": 100 * overlap_f1(ngrams(pred_seq, 2), ngrams(ref_seq, 2)),
        f"{prefix}rougeL_f1": 100 * (2 * lcs_len(pred_seq, ref_seq) / denom if denom else 0.0),
    }


def percentiles(values, q):
    if not values:
        return None
    a = sorted(values)
    pos = (len(a) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    return a[low] * (high - pos) + a[high] * (pos - low) if low != high else a[low]


def distinct_ratio(items, n):
    grams = ngrams(items, n)
    return len(set(grams)) / len(grams) if grams else 0.0


