import numpy as np
import pytest
from scipy.spatial.distance import cdist

from rheon.geometry import project, squared_norm
from rheon.graph import tract_size
from rheon.online import (Calibration, interpolation, projected_queries,
                          _fractional_shell)


def reference(x):
    n = len(x)
    k = tract_size(n)
    d = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(d, np.inf)
    values = []
    for cost in d:
        border = np.sort(cost)[k-1]
        core = cost < border - 1e-12
        shell = abs(cost - border) <= 1e-12
        w = core.astype(float) + shell * (k - core.sum()) / shell.sum()
        w /= k
        mean = w @ x
        var = w @ squared_norm(x - mean)
        values.append(var / border if border else 1.0)
    return np.array(values)


@pytest.mark.parametrize("kind", ["normal", "repeated", "ring", "out_of_span", "constant"])
def test_dynamic_scores(kind):
    rng = np.random.default_rng(4910)
    x = rng.normal(size=(68, 5))
    if kind == "repeated":
        x = np.rint(x)
        x[:15] = 0.0
    if kind == "ring":
        phi = np.arange(len(x)) * (2*np.pi / len(x))
        x = np.column_stack((np.cos(phi), np.sin(phi)))
    if kind == "constant":
        x[:] = 1
    if kind == "out_of_span":
        x[:, -2:] = 0
    y = np.vstack((x[:3], rng.normal(size=(3, x.shape[1]))))
    p = project(x)
    calibration = Calibration.fit(p.scores)
    q, residual2 = projected_queries(p, y)
    actual = calibration.pvalues(q, residual2)
    for j, row in enumerate(y):
        dist = squared_norm(p.scores - q[j]) + residual2[j]
        val, ids, inserted = calibration.insert(q[j], residual2[j], dist)
        complete = np.r_[calibration.score, val]
        complete[ids] = inserted
        full = reference(np.vstack((x[p.order], row)))
        np.testing.assert_allclose(complete, full, atol=1e-12, rtol=0)
        expected = np.mean(full <= full[-1] + 1e-12)
        assert actual[j] == expected


def test_exact_interpolation():
    rng = np.random.default_rng(787)
    x = rng.normal(size=(90, 22))
    p = project(x)
    y, _ = projected_queries(p, x)
    for row, index, weights in interpolation(p.metric(), p.metric(y)):
        assert len(index) == 1 and weights[0] == 1.0 and p.order[index[0]] == row


def test_exchangeable_roles():
    rng = np.random.default_rng(5504)
    x = rng.normal(size=(2400, 8))
    first, second = np.array_split(x, 2)
    for a, b in [(first, second), (second, first)]:
        v = Calibration.fit(a).pvalues(b, np.zeros(len(b)))
        assert abs(np.mean(v <= .05) - .05) < .03
        assert abs(np.mean(v) - .5) < .04
