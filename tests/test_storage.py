"""A missing factor must mean both layouts really exceeded their budgets."""
import numpy as np
import pytest
from scipy import sparse

from rheon import solve


def _network(n):
    edges = sparse.diags([np.ones(n-1), np.ones(n-37)], [1,37], shape=(n,n))
    return (7*sparse.eye(n)-edges-edges.T).tocsr()


def test_skip_two_sparse_permutations(monkeypatch):
    n = 1001
    a = _network(n)
    def unexpected(*args, **kwargs):
        raise AssertionError('reordered an impossible band')
    monkeypatch.setattr(solve, 'reverse_cuthill_mckee', unexpected)
    # Interior vertices have degree four: possible within two steps
    # either side of the diagonal. Thirteen reached in two hops cannot
    # fit within four steps either side, however.
    assert solve.positive_factor(a, budget=8*n*3) is None


@pytest.mark.parametrize('n', [99, 1001])
def test_graph_ball_matches_band_edge(n):
    a = _network(n)
    assert solve._exceeds_band(a, 3)
    assert not solve._exceeds_band(a, 38)
    chain = sparse.diags((-np.ones(n-1), np.full(n, 3.), -np.ones(n-1)),
                         (-1, 0, 1), format='csr')
    assert not solve._exceeds_band(chain, 2)
    assert solve._exceeds_band(chain, 1)
    result = solve.positive_factor(chain, budget=8*n*2)
    y = np.arange(n, dtype=float)
    np.testing.assert_allclose(chain @ result.solve(y), y, atol=1.e-11)


def test_only_reciprocal_distinct_edges_prove_a_band():
    n = 107
    a = sparse.triu(_network(n),format='csr')
    assert not solve._exceeds_band(a, 1)
    x = sparse.eye(n, format='csr')
    x = sparse.csr_matrix((np.repeat(x.data / 3, 3), np.repeat(x.indices, 3), x.indptr*3), shape=x.shape)
    assert not solve._exceeds_band(x, 1)
