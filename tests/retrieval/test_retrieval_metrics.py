from src.eval.retrieval_metrics import (average_precision, bootstrap_ci, ndcg_at_k,
                                        recall_at_k, reciprocal_rank)


def test_perfect_ranking_scores_one():
    ranked, relevant = ["A", "B", "C"], {"A", "B"}
    assert average_precision(ranked, relevant) == 1.0
    assert ndcg_at_k(ranked, relevant) == 1.0
    assert reciprocal_rank(ranked, relevant) == 1.0
    assert recall_at_k(ranked, relevant, 2) == 1.0


def test_relevant_at_rank_two():
    ranked, relevant = ["X", "A", "Y"], {"A"}
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert average_precision(ranked, relevant) == 0.5
    assert recall_at_k(ranked, relevant, 1) == 0.0


def test_nothing_found():
    assert average_precision(["X", "Y"], {"A"}) == 0.0
    assert reciprocal_rank(["X", "Y"], {"A"}) == 0.0


def test_bootstrap_interval_contains_the_mean():
    values = [0.0, 0.5, 1.0, 1.0, 0.25]
    lo, hi = bootstrap_ci(values)
    assert lo <= sum(values) / len(values) <= hi
