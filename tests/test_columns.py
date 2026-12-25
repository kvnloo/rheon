"""Bound device basis growth without cutting a tie or changing a sparse sum."""
import weakref

import numpy as np
import pytest
from scipy import sparse

from rheon import device, spectral


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.is_available():
        pytest.skip("CUDA required")
    return cp


def test_growth_keeps_live_views(gpu):
    from rheon._columns import reserve

    n = 12013
    owner = reserve(gpu, n)
    if owner is None:
        pytest.skip("virtual memory unavailable")
    span = weakref.ref(owner)
    with gpu.cuda.Stream(non_blocking=True):
        first = owner.array(1)
        first[:, 0] = gpu.arange(n, dtype='d')
        count = owner.length // (8*n) + 1
        wider = owner.array(count)
        assert first.data.ptr == wider.data.ptr
        wider[:, -1] = first[:, 0] + 1
        np.testing.assert_array_equal(wider[:, -1].get(), np.arange(n)+1)
        with pytest.raises(MemoryError):
            owner.array(owner.capacity // (8*n) + 1)
        view = wider[:, 0]
        del first, owner, wider
        assert span() is not None
        view *= 2
        np.testing.assert_array_equal(view.get(), np.arange(n)*2)
        del view
        assert span() is None


def test_page_failure_keeps_basis(gpu):
    n = 221
    matrix = sparse.eye(n, format='csr')
    product = device.action(matrix, 'cpu')
    product.csr = device.DeviceCSR(gpu, matrix)
    basis = spectral._Krylov(matrix, None, 'cuda', product=product)
    values = gpu.arange(n*32, dtype='d').reshape(n, 32)
    basis.basis[:] = values

    class NoMemory:
        def array(self, width):
            raise MemoryError('out of pages')

    basis.pages = NoMemory()
    basis._allocate(33, 32)
    assert basis.pages is None and basis.basis.shape[1] >= 33
    np.testing.assert_array_equal(basis.basis[:, :32].get(), values.get())


@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('width', [1, 17, 37])
def test_rotate_strips(gpu, monkeypatch, restart, width):
    from rheon import _columns, geometry

    n, p = 2007, 57
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', (p+width)*8*119)
    rng = np.random.default_rng(8421)
    a = np.asfortranarray(rng.standard_normal((n, p)))
    v = rng.standard_normal((p, width))[:, ::-1]
    with gpu.cuda.Stream(non_blocking=True):
        e = gpu.asarray(a, order='F')
        whole = (e @ gpu.asarray(v)).get()
        out = _columns.rotate(gpu, e, v, restart=restart)
        if restart:
            assert out is None
            out = e[:, :width].get()
            np.testing.assert_array_equal(e[:, width:].get(), a[:, width:])
        else:
            np.testing.assert_array_equal(e.get(), a)
        np.testing.assert_allclose(out, whole, atol=p*np.finfo(float).eps*np.linalg.norm(v), rtol=0)


@pytest.mark.parametrize('width', [3, 11, 26, 35, 81])
def test_reduction_ownership(gpu, monkeypatch, width):
    from rheon import geometry

    n = 1145
    rng = np.random.default_rng(136)
    a = sparse.random(n, n, density=.1, random_state=rng, format='csr')
    op = device.DeviceCSR(gpu, a)
    x = np.asfortranarray(rng.standard_normal((n, width)))
    e = rng.random(width)
    phi = rng.normal(size=n)
    phi /= np.linalg.norm(phi)
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 8*n*2)
    v = op @ x
    for sl in geometry.blocks(width, n):
        z = gpu.empty((n, sl.stop-sl.start), dtype='d')
        op.multiply(device.upload(gpu, x[:, sl]), z, columns=width)
        np.testing.assert_array_equal(z.get(), v[:, sl].get())
    for stationary in (None, phi):
        error = v.get() - x*e
        if stationary is not None:
            error -= np.outer(phi, phi @ x)
        expected = geometry.squared_norm(error.T).max()
        found = spectral._device_error(op, x, e, stationary)
        np.testing.assert_allclose(found, expected, rtol=n*np.finfo(float).eps, atol=0)
