"""Dependency-free Chinese CHARACTER-level ROUGE-F1 (not the paper's ROUGE settings)."""
import collections
import json
import re
from pathlib import Path


def chars(s):
    return list(re.sub(r"\s+", "", s))


def overlap_f1(a, b):
    if not a or not b:
        return 0.0
    overlap = sum((collections.Counter(a) & collections.Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def lcs_length(a, b):
    if len(b) > len(a):
        a, b = b, a
    old = [0] * (len(b) + 1)
    for x in a:
        new = [0]
        for j, y in enumerate(b, 1):
            new.append(old[j-1] + 1 if x == y else max(old[j], new[-1]))
        old = new
    return old[-1]


def score_pair(pred, gold):
    a, b = chars(pred), chars(gold)
    a2 = list(zip(a, a[1:]))
    b2 = list(zip(b, b[1:]))
    rl = 2 * lcs_length(a, b) / (len(a) + len(b)) if a and b else 0.0
    return {"rouge1_f1": overlap_f1(a, b),
            "rouge2_f1": overlap_f1(a2, b2),
            "rougeL_f1": rl}


def summarize(rows):
    if not rows:
        raise ValueError("No predictions to score")
    metrics = [score_pair(r["prediction"], r["reference"]) for r in rows]
    result = {k: round(100 * sum(m[k] for m in metrics) / len(metrics), 2) for k in metrics[0]}
    result["n"] = len(rows)
    return result
