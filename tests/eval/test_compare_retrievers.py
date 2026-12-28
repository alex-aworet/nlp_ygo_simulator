import pytest

from src.eval.compare_retrievers import paired_diff


def test_paired_diff_uses_the_difference_on_each_query():
    a = [0.0, 0.2, 0.5, 0.9]
    assert paired_diff(a, [x + 0.1 for x in a]) == pytest.approx((0.1, 0.1, 0.1))
    mean, lo, hi = paired_diff([0, 1] * 10, [1, 0] * 10)
    assert mean == 0 and lo < 0 < hi
