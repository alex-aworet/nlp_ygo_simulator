"""Ranking metrics for retrieval, for one query at a time.

ranked:   list of retrieved IDs, best first
relevant: set of the IDs labelled as relevant for the query
"""

import math
import random


def reciprocal_rank(ranked, relevant):
    """1 / rank of the first relevant result (0 if none is retrieved)."""
    for i, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked, relevant, k):
    """Share of the relevant IDs found in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def average_precision(ranked, relevant, k=10):
    """Mean of the precision at each rank where a relevant ID appears (top k)."""
    hits, total = 0, 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def ndcg_at_k(ranked, relevant, k=10):
    """Discounted gain of the relevant IDs in the top k, divided by the best possible."""
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def bootstrap_ci(values, n_resamples=1000, seed=42, level=0.95):
    """95% confidence interval of the mean, by resampling the queries with replacement."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int((1 - level) / 2 * n_resamples)]
    hi = means[int((1 + level) / 2 * n_resamples) - 1]
    return lo, hi
