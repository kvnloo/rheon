import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from rheon import Rheon
from rheon.graph import connected, neighborhood, tract_size


def test_exchangeable_contacts():
    x = np.r_[np.linspace(-1, -0.2, 30), np.zeros(25), np.linspace(0.2, 1, 30)]
    y = x + np.finfo(float).eps * np.sin(np.arange(len(x)))
    k = tract_size(len(x))
    a = neighborhood(x[:, None], k)
    b = neighborhood(y[:, None], k)
    np.testing.assert_allclose(a.directed.toarray(), b.directed.toarray(), atol=1e-12, rtol=0)


def test_bridge_probability():
    # Equilateral components, each with an indistinguishable pair of sites.
    q = np.arange(3) * (2 * np.pi / 3)
    xy = np.repeat(np.column_stack([np.cos(q), np.sin(q)]), 2, axis=0)
    local = neighborhood(xy, 1)
    h, groups = connected(xy, sparse.csr_matrix(local.directed), local)
    assert groups == 3
    a = np.asarray(h.todense())
    c = np.repeat(np.arange(3), 2)
    # Each component splits its bridge among 2 x 2 x 2 tied pairs.
    np.testing.assert_allclose(a[c[:, None] != c], np.exp(-1) / 8, rtol=0, atol=1e-15)


def _circle(n):
    angle = (2 * np.pi / n) * np.arange(n)
    return np.column_stack((np.cos(angle), np.sin(angle)))


@pytest.mark.parametrize("n, lobes", [(94, 3), (124, 3), (184, 7)])
@pytest.mark.parametrize("root", [None, 0])
def test_mirrored_source(n, lobes, root):
    angle = np.arange(n) * 2 * np.pi / n
    x = _circle(n) * (2 + np.cos(lobes * angle))[:, None]
    _equivalent(x, root)


@pytest.mark.parametrize("root", [None, 0])
@pytest.mark.parametrize("m, n", [(4, 32), (5, 21), (8, 32)])
def test_symmetric_components(m, n, root):
    x = np.vstack([_circle(n) + 6 * q for q in _circle(m)])
    _equivalent(x, root)


def _equivalent(x, root):
    rng = np.random.default_rng(5428807)
    p = rng.permutation(len(x))
    inv = np.argsort(p)
    q = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    scale = np.sqrt(13.)
    y = scale * x[p] @ q + 3
    a = Rheon().fit(x, root=root)
    b = Rheon().fit(y, root=None if root is None else inv[root])
    assert a.n_cycles_ == b.n_cycles_ and a.abstained_ == b.abstained_
    assert a.kinetic_rank_ == b.kinetic_rank_
    if a.support_.get("groups", 1) == 1:
        assert abs(a.support_["bits"] - b.support_["bits"]) < 1e-12
    else:
        assert a.support_["lower"] <= b.support_["upper"] + 1e-12
        assert b.support_["lower"] <= a.support_["upper"] + 1e-12
    sgn_vel = np.ones(len(x), dtype=np.float64)
    if a.n_cycles_:
        c, d = a.cyclic_phase_, b.cyclic_phase_[inv]
        wave = np.exp(1j * (c[:, None] + d[:, None] * np.array([-1, 1])))
        errs = np.max(abs(wave - wave[0]), axis=0)
        assert float(np.min(errs)) < 1e-12
        if errs[1] < errs[0]:
            # Unoriented circular components transform with chiral sign -1 under reflection;
            # rooted components use gradient flow (+1).
            for vg in getattr(a, "_vel_graphs", []) or []:
                if vg.get("is_circular"):
                    sgn_vel[vg["orig_idx"]] = -1.0
    for key in ("pseudotime_", "root_distance_", "fate_entropy_"):
        first, second = getattr(a, key), getattr(b, key)
        if first is not None:
            np.testing.assert_allclose(first, second[inv], atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.growth_rate_, sgn_vel * b.growth_rate_[inv], atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.velocity_ @ q, sgn_vel[:, None] * b.velocity_[inv] / scale, atol=1e-12, rtol=0)
    left, right = a.fate_probs_, b.fate_probs_[inv]
    assert left.shape == right.shape
    i, j = linear_sum_assignment(cdist(left.T, right.T, "sqeuclidean"))
    np.testing.assert_allclose(left[:, i], right[:, j], atol=1e-12, rtol=0)


@pytest.mark.parametrize("n, d", [(61, 2), (131, 4), (239, 15)])
def test_external_tie_completeness(n, d):
    from rheon.graph import _interfaces

    rng = np.random.default_rng(7345)
    x = rng.integers(-2, 3, size=(n, d)).astype(float)
    labels = rng.integers(9, size=n)
    k = tract_size(n)
    local = neighborhood(x, k)
    i, j, values = _interfaces(x, labels, 9, local)
    distance = cdist(x, x, "sqeuclidean")
    distance[labels[:, None] == labels] = np.inf
    best = np.array([distance[labels == q].min() for q in range(9)])
    a, b = np.nonzero(distance == best[labels, None])
    np.testing.assert_array_equal(np.sort(i * n + j), np.sort(a * n + b))
    np.testing.assert_allclose(values, distance[i, j])


@pytest.mark.parametrize("n, waves", [(94, 3), (184, 7), (363, 4)])
def test_ritz_uncertainty(n, waves):
    from scipy.linalg import orthogonal_procrustes
    from rheon.graph import transport
    from rheon.kinetic import harmonics

    t = np.arange(n) * (2 * np.pi / n)
    x = _circle(n) * (2 + np.cos(waves * t))[:, None]
    graph = transport(x, neighborhood(x, tract_size(n)))
    a = harmonics(graph.symmetric, graph.degree)
    b = harmonics(graph.symmetric, graph.degree, exact=True)
    assert a.rank == b.rank
    np.testing.assert_array_equal(a.poles, b.poles)
    for (ix, u), (jx, v) in zip(a.frequencies(), b.frequencies(), strict=True):
        np.testing.assert_array_equal(ix, jx)
        rotation, _ = orthogonal_procrustes(a.vectors[:, ix], b.vectors[:, jx])
        first, second = a.right[:, ix], b.right[:, jx]
        error = np.linalg.norm(first @ rotation - second, axis=1).max()
        ua = u * np.linalg.norm(first, axis=1).max()
        ub = v * np.linalg.norm(second, axis=1).max()
        assert error <= ua + ub
