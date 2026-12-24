"""Algebra and search coverage for tied covariance blocks."""
import numpy as np
import pytest
from scipy.linalg import expm

from rheon import frame
from rheon.geometry import project


def test_weighted_witness():
    x = np.eye(3)
    colors = np.array([1, 1, 2])
    marks = frame._Witnesses(x, frame._radius(x))
    assert marks.reflection(0, 1, colors)
    assert not marks.reflection(0, 2, colors)
    x[-1] += x[0]
    marks = frame._Witnesses(x, frame._radius(x))
    assert not marks.reflection(0, 1, colors)


@pytest.mark.parametrize("n", [33, 128])
def test_commuting_projection(n):
    # Two distinct real frequency pairs, mixed by a small change of basis.
    idx = np.arange(n)
    a = idx * 2 * np.pi / n
    x = np.column_stack([np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a)])
    x *= np.sqrt(2. / n)
    shifts = [(idx, (idx + 1) % n), (idx, (-idx) % n)]
    g = np.random.default_rng(75022).normal(size=(4, 4))
    y = x @ expm((g - g.T) * 1.e-5)
    q = frame._commuting_basis(y, shifts, np.array([0, 0, 2, 2]))
    z = y @ q
    for block in [slice(2), slice(2, 4)]:
        np.testing.assert_allclose(z[:, block] @ z[:, block].T,
                                   x[:, block] @ x[:, block].T, rtol=0, atol=1.e-12)


@pytest.mark.parametrize("cross", [False, True])
def test_product_symmetries(cross, monkeypatch):
    # Many interchangeable axes. A verified reflection identifies the
    # extremal candidates at each depth without visiting their factorial
    # number of orderings.
    k, m = 8, 12
    u = np.arange(k) * 2 * np.pi / k
    c = 2. * np.column_stack((np.cos(u), np.sin(u)))
    y = np.eye(m)
    if cross:
        y = np.vstack([y, -y])
    x = np.column_stack((np.repeat(y, k, axis=0), np.tile(c, (len(y), 1))))
    rng = np.random.default_rng(728496)
    x = x[rng.permutation(len(x))]
    x = x @ np.linalg.qr(rng.normal(size=(m+2, m+2)))[0]
    visits = []
    register = frame._register

    def measure(*args, **kwargs):
        visits.append(args[3])
        return register(*args, **kwargs)

    monkeypatch.setattr(frame, "_register", measure)
    p = project(x)
    assert len(visits) <= len(p.values)**2
    np.testing.assert_allclose(p.scores @ p.axes.T * p.scale + p.center, x[p.order],
                               rtol=0, atol=1.e-12)
    np.testing.assert_allclose(p.axes.T @ p.axes, np.eye(len(p.values)),
                               rtol=0, atol=1.e-12)
