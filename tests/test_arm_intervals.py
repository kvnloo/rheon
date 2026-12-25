"""Membership and work in the upper-level forest of arrival ranks."""
import numpy as np
from scipy import sparse

from rheon.fate import arms


def _edges(i, j, n):
    graph = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return graph + graph.T


def test_each_height_is_visited_without_rescanning_all_cells():
    calls = []

    class Heights(np.ndarray):
        def max(self, *args, **options):
            calls.append(self.size)
            return super().max(*args, **options)

    n = 97
    x = np.arange(n - 1)
    rank = np.arange(1., n + 1).view(Heights)
    assert arms(rank, _edges(x, x + 1, n)) == []
    assert calls.count(n) <= 1


def test_arms_of_three_heights_and_an_isolated_path():
    # First the two later branches meet; together they meet a third
    # one at a lower level. A fourth arm joins all three before the
    # final component arrives. The older memberships stay distinct.
    n = 56
    tips = np.arange(4, 44).reshape(4, 10)
    row = np.r_[tips[:, :-1].ravel(), 0, 0, 0, 1, 1, 2, 2, 3, np.arange(44, n - 1)]
    col = np.r_[tips[:, 1:].ravel(), 4, 14, 1, 24, 2, 34, 3, 43, np.arange(45, n)]
    rank = np.r_[12., 9., 6., 3., np.arange(17., 57.), np.arange(2., 14.)]
    found = arms(rank, _edges(row, col, n))
    expected = [(t.tolist(), float((rank[t] - stop).sum() / n))
                for t, stop in zip(tips, [12, 12, 9, 6])]
    assert sorted((v.tolist(), e) for v, e in found) == expected
