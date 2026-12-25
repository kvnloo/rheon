"""Powers of a symmetric sparse operator, with no panel round trips."""
import sys

import numpy as np
import pytest
from scipy import sparse

from rheon import device


@pytest.fixture
def array(monkeypatch):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setitem(sys.modules, "torch", None)
    return cp


def _graph(n):
    i = np.arange(n)
    w = sparse.csr_matrix((1 + (i % 5), (i, (i + 1) % n)), shape=(n, n))
    w = w + w.T
    degree = w.sum(axis=1).A1
    scale = sparse.diags(1. / np.sqrt(degree))
    return (scale @ w @ scale).tocsr(), np.sqrt(degree / degree.sum())


def test_steps_remain_on_the_device(array, monkeypatch):
    h, u = _graph(257)
    a = device.DeviceCSR(array, h)
    x = np.random.default_rng(21).normal(size=(len(u), 9))
    multiply = a.multiply
    steps = []

    def record(src, dst):
        steps.append((src.data.ptr, dst.data.ptr))
        return multiply(src, dst)

    monkeypatch.setattr(a, "multiply", record)
    state = device.ColumnPowers(a, u, x)
    before = state.go(4)
    state.go(4)
    after = state.go(7)
    np.testing.assert_array_equal(after[:9], before)
    assert len(steps) == 7
    assert steps[0][0] != steps[0][1]
    assert all(pair == steps[0][::(-1)**j] for j, pair in enumerate(steps))


@pytest.mark.parametrize("d", [0, 1, 7, 32, 35, 129])
def test_all_moments(array, d):
    n, steps = 997, 9
    h, u = _graph(n)
    a = device.DeviceCSR(array, h)
    x = np.random.default_rng(27).normal(size=(d, n)).T
    x = np.ldexp(x, np.resize([-460, 0, 460], d))[::-1]
    if d >= 2:
        x[:, 1] = u
    if d >= 3:
        x[:, -1] = 0.
    original = x.copy()
    v = x - np.outer(u, u @ x)
    expected = []
    for i in range(2 * steps + 1):
        expected.append(np.einsum("ij,ij->j", v, v if not i else y))
        y = h @ (v if not i else y)
    # The normalized operator is a contraction. Bound rounding in the
    # two projections and power products relative to each input norm.
    bound = (n + 2 * steps) * np.finfo(float).eps * np.einsum("ij,ij->j", x, x)
    stream = array.cuda.Stream(non_blocking=True)
    with stream:
        for inputs in (x, array.asarray(x)):
            state = device.ColumnPowers(a, u, inputs)
            for count in (0, 1, steps):
                actual = state.go(count)
                assert actual.shape == (2 * count + 1, d)
                assert np.all(abs(actual - expected[:len(actual)]) <= bound)
            if inputs is not x:
                np.testing.assert_array_equal(inputs.get(), original)
    np.testing.assert_array_equal(x, original)
