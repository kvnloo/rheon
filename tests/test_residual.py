"""Stay in CSR summation order when computing the harmonic error radius."""
import numpy as np
import pytest
from scipy import sparse

from rheon import kinetic
from rheon.device import action, DeviceCSR, upload


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip:
        pytest.skip('CUDA required')
    return cp


def problem(m, n=671):
    rng = np.random.default_rng(m)
    a = sparse.random(n, n, density=.18, random_state=rng,
                      data_rvs=rng.standard_normal, format='csr')
    a = a + a.T
    values = np.sort(rng.standard_normal(m))[::-1]
    values[0] = 1.
    v = rng.standard_normal((2*m, n))[::2, ::-1].T
    degree = np.exp(rng.standard_normal(n))
    scale = np.sqrt(degree / degree.sum())
    row = np.finfo(float).eps * (np.diff(a.indptr) + 2.)
    return a, values, v, degree, scale, row/(1-row)


@pytest.mark.parametrize('width', [1, 4, 8, 29, 65])
@pytest.mark.parametrize('exp', [0, -700, 630])
def test_ordered_cancellation(gpu, width, exp):
    a, e, v, deg, scale, gamma = problem(width)
    x = np.ldexp(v, exp)
    y = x*e
    expected = np.abs(a @ x - y) + gamma[:, None] * (abs(a) @ abs(x) + abs(y))
    with gpu.cuda.Stream(non_blocking=True):
        mat = DeviceCSR(gpu, a)
        errors, source = mat.residual(x, e, upload(gpu, gamma))
        np.testing.assert_array_equal(source.get(), x)
        np.testing.assert_array_equal(errors.get(), expected)


def test_errors_with_fallback(gpu, monkeypatch):
    a, e, x, deg, scale, gamma = problem(15)
    op = action(a, 'cpu')
    op.csr = DeviceCSR(gpu, a)
    assert a.has_canonical_format
    expected = kinetic._residuals(a, e, x, gamma, scale, None)
    calls = []
    original = op.csr.residual

    def record(*a):
        calls.append(True)
        return original(*a)

    def fail(*a):
        calls.append(False)
        raise gpu.cuda.memory.OutOfMemoryError(256, 1)

    for fn in (record, fail):
        monkeypatch.setattr(op.csr, 'residual', fn)
        for r, t in zip(kinetic._residuals(a, e, x, gamma, scale, op), expected):
            np.testing.assert_array_equal(r, t)
    assert calls == [True, False]


def test_strided_allowance(gpu):
    a, e, v, _, _, gamma = problem(5)
    padded = gpu.zeros((len(gamma), 2))
    padded[:, 0] = upload(gpu, gamma)
    mat = DeviceCSR(gpu, a)
    errors, _ = mat.residual(v, e, padded[:, 0])
    expected = np.abs(a @ v - v*e) + gamma[:, None]*(abs(a) @ abs(v) + abs(v*e))
    np.testing.assert_array_equal(errors.get(), expected)
