"""Expanded nominations recover the ordinary reversible graph."""
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from rheon import graph
from rheon.geometry import EPS


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    if not cp.is_available() or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("integer matrix instructions required")
    return cp


def inputs():
    rng = np.random.default_rng(1531)
    a = rng.normal(size=(261, 11))
    b = rng.normal(size=(1523, 43))
    b /= np.linalg.norm(b, axis=1)[:, None]
    b[0] = 0.
    separated = np.vstack((a, a + 50.))
    return [a[:129], a[::-1, ::2], np.repeat(a, 3, axis=0), a*2.**-170,
            np.zeros((256, 1)), separated, b, rng.normal(size=(2537, 8))]


@pytest.mark.parametrize('x', inputs(), ids=['short', 'view', 'ties', 'tiny', 'same', 'apart', 'hub', 'far'])
def test_reversible_walk(gpu, x):
    from rheon._mesh import Nominations

    n, d = x.shape
    original = graph.neighborhood(x, device='cuda')
    h, degree = graph.normalized(graph.reversible(original), inplace=True)
    h.sort_indices()
    stationary = np.sqrt(degree / degree.sum())
    connected = connected_components(h, directed=False)[0] == 1
    limit = (2*np.diff(h.indptr).max() + 32 + 2*d) * EPS
    with gpu.cuda.Stream(non_blocking=True):
        use = Nominations.of(gpu, x)
        assert use is not None and use.stride == original.stride
        width = use.k * use.bits
        raw = np.unpackbits(use.packed[:-3].reshape(n, -1), axis=1, bitorder='little')
        ids = raw[:, :width].reshape(n, use.k, use.bits) @ (1 << np.arange(use.bits))
        np.testing.assert_array_equal(ids, original.index)
        np.testing.assert_array_equal(use.cut, original.squared[:, -1])
        np.testing.assert_array_equal(np.flatnonzero(np.diff(use.shells[0])), original.tied)
        with use.expand() as first:
            assert first.connected == connected
            np.testing.assert_array_equal(first.ptr.get(), h.indptr)
            np.testing.assert_array_equal(first.col.get(), h.indices)
            actual = first.data.get()
            np.testing.assert_allclose(actual, h.data, atol=0., rtol=limit)
            np.testing.assert_allclose(first.stationary, stationary, atol=0., rtol=limit)
            result = (first @ stationary).get()
            np.testing.assert_allclose(result, stationary, atol=limit)
        assert first.data is first.col is first.ptr is None
        with use.expand() as second:
            np.testing.assert_array_equal(second.data.get(), actual)
        if d == 43:
            assert np.diff(h.indptr).max() > 1024


def test_packing_outside_integer_domain(gpu):
    from rheon._mesh import Nominations

    for shape in [(54, 2), (203, 129)]:
        assert Nominations.of(gpu, np.zeros(shape)) is None


def test_private_storage(gpu, monkeypatch):
    from rheon._mesh import Nominations

    pool = gpu.cuda.MemoryPool()
    monkeypatch.setattr(gpu.cuda, 'MemoryPool', lambda: pool)
    use = Nominations.of(gpu, np.random.default_rng(65).normal(size=(1000, 3)))
    assert pool.total_bytes() == 0
    with pytest.raises(RuntimeError, match='interrupted'):
        with use.expand() as matrix:
            assert pool.used_bytes() >= matrix.data.nbytes
            raise RuntimeError('interrupted')
    assert pool.used_bytes() == pool.total_bytes() == 0
