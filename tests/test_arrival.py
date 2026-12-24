import numpy as np
import pytest
from scipy import sparse
from scipy.stats import rankdata, spearmanr

from rheon.arrival import (Arrival, _log_resolvent, boundary_order, conditioned,
                           terminal_multiplicity)
from rheon.graph import neighborhood, tract_size, transport
from rheon.kinetic import harmonics


@pytest.mark.parametrize("n", [41, 180])
def test_first_passage(n):
    rng = np.random.default_rng(5507)
    x = rng.normal(size=(n, 7))
    x[n//2:] += 1.7
    local = neighborhood(x, tract_size(n))
    g = transport(x, local)
    a = Arrival(g, local)
    p = g.p.toarray()
    ref = np.linalg.inv(np.eye(n) - a.alpha * p)
    for index in (0, 4, n-1):
        z = np.log(ref[:, index])
        np.testing.assert_allclose(a.log_green(index), z, atol=1e-9, rtol=0)
        slow = _log_resolvent(g.p, index, a.decay)
        np.testing.assert_allclose(slow, z, atol=1e-12, rtol=0)
        dist, chart, ecc = a.fields(index)
        assert dist[index] == 0
        assert dist.max() == 1
        work = p @ (-np.log(p @ np.exp(z)))
        expected = local.average(rankdata(work) / (n + 1))
        np.testing.assert_allclose(chart, expected, atol=1e-13)
        assert np.isfinite(ecc)


def test_deep_log_tail():
    n = 210
    p = sparse.diags([np.ones(n-1), np.ones(n-1)], [-1, 1])
    p = (sparse.diags(1 / p.sum(axis=1).A.ravel()) @ p).tocsr()
    z = _log_resolvent(p, 0, 4)
    assert np.isfinite(z).all() and z[-1] < np.log(np.finfo(float).tiny)
    assert np.all(np.diff(z) < 0)
    expected = np.logaddexp(z[:-2], z[2:]) - np.log(2) - 4
    assert np.max(abs(expected - z[1:-1])) < 1e-11


def test_conditioning():
    rng = np.random.default_rng(553)
    n = 335
    t = np.sort(rng.random(n))
    x = np.column_stack((t, t*t)) + rng.normal(size=(n, 2))/100
    local = neighborhood(x, tract_size(n))
    graph = transport(x, local)
    a = Arrival(graph, local)
    modes = harmonics(graph.symmetric, graph.degree)
    u = boundary_order(a, modes)
    assert abs(spearmanr(u.potential, t)[0]) > 0.99
    for origin, sign in ((0, 1), (n-1, -1)):
        _, rooted, _ = a.fields(origin)
        f = conditioned(rooted, u.potential, origin)
        b = conditioned(rooted, 1-u.potential, origin)
        assert np.allclose(f, b)
        assert sign * spearmanr(f, t)[0] > 0.99


@pytest.mark.parametrize("n, d", [(7, 2), (95, 18), (991, 9)])
def test_terminal_participation(n, d):
    rng = np.random.default_rng(111)
    x = rng.normal(size=(n, d))
    chart = rng.uniform(.01, 1, size=n)
    k = int(np.ceil(np.sqrt(n)))
    u = chart**(k-1)
    u /= u.sum()
    centered = np.sqrt(u)[:, None] * (x - u @ x)
    spectrum = np.linalg.svd(centered, compute_uv=False)**2
    reference = spectrum.sum()**2 / (spectrum @ spectrum)
    obs = terminal_multiplicity(chart, x, k)
    np.testing.assert_allclose(obs, reference, atol=1e-12, rtol=0)
    q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    rotated = terminal_multiplicity(chart, x @ q + rng.normal(size=d), k)
    np.testing.assert_allclose(obs, rotated, atol=1e-12, rtol=0)
    assert terminal_multiplicity(chart, np.ones_like(x), k) == 1.0


def test_terminal_equal_alternatives():
    x = np.eye(4)
    mass = np.full(2 * len(x), .5)
    value = terminal_multiplicity(mass, np.vstack((x, -x)), 3)
    assert value == 4.0
