"""Coordinate isolation must not alter repeated or numerically coincident sites."""
import numpy as np
import pytest
from scipy import sparse
from scipy.spatial import cKDTree

from rheon.geometry import EPS, squared_norm
from rheon.locations import site_index


def reference(scores, width):
    n, d = scores.shape
    radius = np.sqrt(squared_norm(scores))
    tolerance = 2 * max(n, width) * EPS * radius.max()
    order = np.argsort(radius, kind="stable")
    adjacent = np.diff(radius[order]) <= tolerance
    idx = order[np.r_[adjacent, False] | np.r_[False, adjacent]]
    labels = np.arange(n)
    if len(idx):
        unique, first, group = np.unique(scores[idx], axis=0, return_index=True, return_inverse=True)
        pairs = cKDTree(unique).query_pairs(tolerance, output_type="ndarray")
        edges = sparse.csr_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=(len(unique),)*2)
        count, tie = sparse.csgraph.connected_components(edges, directed=False)
        smallest = np.full(count, n)
        np.minimum.at(smallest, tie, idx[first])
        labels[idx] = smallest[tie][group.ravel()]
    return np.unique(labels, return_inverse=True)[1]


@pytest.mark.parametrize("power", [-530, -424, 0, 401])
def test_axis_exclusion(power):
    rng = np.random.default_rng(293)
    n, d = 1972, 17
    unit = rng.normal(size=(n, d))
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    unit[::11] = unit[0]
    unit[1::13] = unit[1]
    unit[4:10] = 0.
    unit[4:10, 0] = n * EPS * np.array([0., 1., 3., 5., 8., 11.])
    for x in (unit, unit[::-1], np.zeros_like(unit), rng.normal(size=unit.shape)):
        x = np.ldexp(x, power)
        np.testing.assert_array_equal(site_index(x, d), reference(x, d))
