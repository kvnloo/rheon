import numpy as np
import pytest
from scipy.linalg import expm

from rheon.graph import neighborhood, tract_size, transport
from rheon.kinetic import harmonics, trace_interval


@pytest.mark.parametrize("n", [17, 60, 133, 415])
def test_kinetic_trace_and_poles(n):
    rng = np.random.default_rng(71)
    v = rng.random(n) * np.pi * 1.8
    y = np.column_stack([np.cos(v), np.sin(v)]) + rng.normal(size=(n, 2)) / 30
    graph = transport(y, neighborhood(y, tract_size(n)))
    b, h = graph.degree, graph.symmetric
    modes = harmonics(h, b)
    full = harmonics(h, b, exact=True)
    exact = np.trace(expm(modes.time * (h.toarray() - np.eye(n))))
    assert modes.lower - 1e-11 <= exact <= modes.upper + 1e-11
    assert full.rank == modes.rank == int(np.rint(exact))
    assert np.array_equal(modes.poles, full.poles)
    error = graph.p @ modes.right - modes.right * modes.values
    assert np.max(abs(error)) < 1e-10
    assert np.allclose(modes.right[:, 0], 1)
    e = np.linalg.eigvalsh(h.toarray())[::-1]
    for stop in (1, n // 4, n // 2, n-1, n):
        lo, hi = trace_interval(e[:stop], n, modes.time, h.diagonal().sum(),
                                h.multiply(h).sum())
        assert lo - 1e-11 <= exact <= hi + 1e-11
