import numpy as np
import pytest
from scipy import sparse

from rheon.graph import normalized
from rheon.spectral import leading


def cycle(n):
    i = np.arange(n)
    w = sparse.csr_matrix((np.ones(n), (i, (i + 1) % n)), shape=(n, n))
    return w + w.T


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("deflate", [False, True])
def test_complete_boundary(joined, deflate):
    a, b = 12, 20
    if joined:
        graph = sparse.kronsum(cycle(a), cycle(b), format="csr")
    else:
        graph = sparse.kron(sparse.eye(a), cycle(b), format="csr")
    h, d = normalized(graph)
    matrix = h.toarray()
    stationary = None
    if deflate:
        stationary = np.sqrt(d / d.sum())
        matrix -= np.outer(stationary, stationary)
    e = np.linalg.eigvalsh(matrix)[::-1]
    n = len(e)
    precision = np.finfo(float).eps * n
    for count in (2, 3, 5, 8, 15, 40):
        values, vectors = leading(h, count, stationary)
        m = len(values)
        assert m in (np.sum(e >= e[count - 1] - precision), n)
        np.testing.assert_allclose(values, e[:m], rtol=0., atol=precision)
        residual = matrix @ vectors - vectors * values
        assert np.max(np.linalg.norm(residual, axis=0)) < precision
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(m),
                                   rtol=0., atol=precision)


def test_torus_doublets():
    a, b = 16, 64
    w = sparse.kronsum(cycle(a), cycle(b), format="csr")
    h, d = normalized(w)
    x = np.cos(2 * np.pi * np.arange(a) / a)
    y = np.cos(2 * np.pi * np.arange(b) / b)
    expected = np.sort(np.add.outer(x, y).ravel() / 2)[::-1][1:]
    v = np.sqrt(d / d.sum())
    precision = np.finfo(float).eps * len(v)
    for count in (3, 8):
        values, vectors = leading(h, count, v)
        m = np.sum(expected >= expected[count - 1] - precision)
        np.testing.assert_allclose(values[:m], expected[:m], atol=precision, rtol=0)
        r = h @ vectors - vectors * values - np.outer(v, v @ vectors)
        assert np.max(np.linalg.norm(r, axis=0)) <= precision


@pytest.mark.parametrize("bridge", [1.e-3, 1.e-6, 1.e-9, 1.e-12, 0.])
def test_stationary_deflation_stays_orthogonal(bridge):
    from rheon.spectral import _blocks, spectrum

    a, b = 23, 25
    n = a + 3 * b
    matrix = sparse.block_diag([cycle(a), cycle(b), cycle(b), cycle(b)], format="csr")
    coupling = sparse.csr_matrix(([bridge], ([0], [a])), shape=(n, n))
    matrix = matrix + coupling + coupling.T
    matrix.eliminate_zeros()
    h, degree = normalized(matrix)
    v = np.sqrt(degree / degree.sum())
    # The four rings, although the first two are coupled a little.
    members = np.split(np.arange(n), [a, a + b, a + 2 * b]) if not bridge else [np.arange(a + b), np.arange(a + b, a + 2 * b), np.arange(a + 2 * b, n)]
    solvers = [spectrum(h[ix][:, ix].tocsr()) for ix in members]
    dense = h.toarray() - np.outer(v, v)
    expected = np.linalg.eigvalsh(dense)[::-1]
    bound = n * np.finfo(float).eps
    for count in (4, 8, 15):
        values, vectors = _blocks(h, count, v, members, solvers)
        m = np.sum(expected >= expected[count-1] - bound)
        q = vectors[:, :m]
        assert q.shape[1] == m
        assert np.max(abs(expected[:m] - values[:m])) < bound
        residual = dense @ q - q * values[:m]
        assert np.max(np.linalg.norm(residual, axis=0)) < bound
        assert np.max(abs(q.T @ q - np.eye(m))) < bound
        assert np.max(abs(q.T @ v)) < bound
