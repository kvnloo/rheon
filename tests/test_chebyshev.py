"""Matrix polynomials of the entire walk, including its endpoints."""
import sys

import numpy as np
import pytest
from scipy import sparse

from rheon.device import DeviceCSR


@pytest.fixture
def array(monkeypatch):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setitem(sys.modules, "torch", None)
    return cp


def _cycle(n):
    cols = np.arange(n)
    right = sparse.csr_matrix((np.full(n, 0.5), (cols, (cols + 1) % n)), shape=(n, n))
    return right + right.T


@pytest.mark.parametrize("width", [0, 1, 7, 31, 32, 65, 129])
def test_cycle_polynomial(array, width):
    n = 512
    x = np.random.default_rng(128).normal(size=(width, n)).T[::-1]
    if width:
        x[:, 0] = 1.
    if width > 1:
        x[:, 1] = np.where(np.arange(n) % 2, -1., 1.)
        x[:, -1] *= 2. ** -300
    before = x.copy()
    # T_k of the ring average is the average of the two shifts by k.
    matrix = DeviceCSR(array, _cycle(n))
    stream = array.cuda.Stream(non_blocking=True)
    with stream:
        for count in (1, 2, 3, 57):
            weights = np.random.default_rng(count).standard_normal(count)
            expected = sum(w * (np.roll(x, j, axis=0) + np.roll(x, -j, axis=0)) / 2
                           for j, w in enumerate(weights))
            scale = np.sum(np.abs(weights) * (1 + np.arange(count) ** 2))
            tol = 2 * np.finfo(float).eps * scale * np.linalg.norm(x, axis=0)
            for src in (x, array.asarray(x.T).T):
                out = matrix.chebyshev(src, weights)
                assert out.shape == x.shape
                assert np.all(abs(out.get() - expected) <= tol)
                if src is not x:
                    np.testing.assert_array_equal(src.get(), before)
    np.testing.assert_array_equal(before, x)


def test_series_reuses_scratch(array):
    n, d = 191, 10
    matrix = DeviceCSR(array, _cycle(n))
    scratch = array.empty((2, n, d), dtype=array.float64)
    out = array.empty((n, d), dtype=array.float64)
    x = array.arange(3*n*d, dtype=array.float64).reshape(n, -1)[:, d:2*d]
    for order in (63, 64):
        weights = np.zeros(order + 1)
        weights[-1] = 1.
        ans = matrix.chebyshev(x, weights, work=scratch, out=out)
        assert ans is out
        a = x.get()
        np.testing.assert_array_equal(ans.get(), (np.roll(a, order, 0) + np.roll(a, -order, 0)) / 2)


def test_check_polynomial_shapes(array):
    m = DeviceCSR(array, _cycle(17))
    x = np.zeros((17, 3))
    for w in ([], 1., [[1., 2.]]):
        with pytest.raises(ValueError):
            m.chebyshev(x, w)
    for invalid in (x[:, 0], x[1:], x.T):
        with pytest.raises(ValueError):
            m.chebyshev(invalid, [1., 2.])
    with pytest.raises(ValueError):
        m.chebyshev(x, [1.], work=array.zeros((2, 17, 3), dtype=array.float32))
    with pytest.raises(ValueError):
        m.chebyshev(x, [1.], out=array.zeros((3, 17), dtype=array.float64).T)
