import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.distance import pdist

from rheon.geometry import project


@pytest.mark.parametrize("shape", [(103, 7), (47, 111), (35, 2)])
def test_geometry(tmp_path, shape):
    try:
        import h5py
    except ImportError:
        h5py = None

    rng = np.random.default_rng(82)
    x = rng.normal(size=shape) @ np.diag(rng.uniform(size=shape[1]))
    p = project(x)
    assert np.isclose(np.sum(p.values), 1)
    assert np.allclose(p.scores @ p.axes.T * p.scale + p.center, x[p.order])
    target = pdist(p.inverse_rows(p.metric()))
    order = rng.permutation(len(x))
    rot = np.linalg.qr(rng.normal(size=(shape[1],) * 2))[0]
    q = project(17 * x[order] @ rot + 91)
    assert np.allclose(pdist(q.inverse_rows(q.metric())[np.argsort(order)]), target, atol=1e-12)
    for form in (sparse.coo_matrix, sparse.csr_matrix, sparse.csc_matrix):
        p1 = project(form(x))
        assert np.array_equal(p1.scores, p.scores)
    if h5py is not None:
        with h5py.File(tmp_path / "feature.h5", "w") as file:
            p1 = project(file.create_dataset("x", data=x, chunks=True))
            assert np.allclose(p1.scores, p.scores)
    assert np.allclose(p.transform(x)[p.order], p.scores)
    assert np.allclose(pdist(p.scores) * p.scale, pdist(x[p.order]))


def test_repeated_eigenvalues():
    rng = np.random.default_rng(111)
    z = rng.normal(size=(99, 5))
    x = np.linalg.qr(z - z.mean(0))[0] * [5, 5, 3, 2, 2]
    q = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    a, b = project(x), project(x @ q)
    assert np.allclose(a.values, b.values, rtol=0, atol=1e-13)
    assert np.allclose(a.scores, b.scores, rtol=0, atol=1e-12)


def test_degenerate_geometry():
    assert project(np.ones((120, 8))).scores.shape == (120, 0)
    assert project(np.tile(np.arange(60), (3, 1)).T).values.shape == (1,)
    with pytest.raises(ValueError):
        project(np.array([[np.nan, 0], [2, 3]]))
