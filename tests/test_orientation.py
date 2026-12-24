from itertools import permutations

import numpy as np
import pytest

from rheon.geometry import project
from rheon.graph import neighborhood, tract_size, transport
from rheon.orientation import (flow, ordinal_evidence, orientation, tangent,
                               velocity_evidence)


def test_permutation_bound():
    labels = np.array([1, 2, 2, 3, 4, 5, 6])
    x = np.arange(len(labels))
    i, j = np.triu_indices(len(x), 1)
    all_labels = np.array(list(permutations(labels)))
    stat = np.sign(all_labels[:, j] - all_labels[:, i]).sum(axis=1)
    for k in np.unique(stat):
        y = all_labels[np.argmax(stat == k)]
        e = ordinal_evidence(x, y)
        assert e.sign == np.sign(k)
        assert e.pvalue >= np.mean(abs(stat) >= abs(k)) - 1e-12
    assert ordinal_evidence(np.arange(90), np.arange(90)).weight(90) > 0.99
    assert ordinal_evidence(x, np.ones(len(x))).weight(1) == 0.0


def test_continuity_equation():
    rng = np.random.default_rng(314)
    X = rng.normal(size=(260, 16))
    proj = project(X)
    y = proj.metric()
    graph = transport(y, neighborhood(y, tract_size(len(y))))
    u = rng.uniform(size=len(X))
    beta = 4.5
    vel, src = flow(graph, u, beta, proj)
    current = (u[None, :] - u[:, None]) * graph.weight.toarray() * beta
    ref = np.sum(current[:, :, None] * (X[proj.order][None] - X[proj.order][:, None]), axis=1)
    ref /= (2 * graph.degree[:, None])
    np.testing.assert_allclose(vel[proj.order], ref, atol=1e-12, rtol=0)
    np.testing.assert_allclose(src[proj.order], current.sum(axis=1) / graph.degree,
                               atol=1e-12, rtol=0)
    assert abs(src[proj.order] @ graph.degree) < 1e-10


@pytest.mark.parametrize("flip", [-1, 1])
def test_spherical_prior(flip):
    rng = np.random.default_rng(657)
    n, d = 550, 24
    t = rng.uniform(size=n)
    x = np.column_stack([t, t*t]) @ rng.normal(size=(2, d))
    x += rng.normal(size=x.shape) / 40
    proj = project(x)
    y = proj.metric()
    g = transport(y, neighborhood(y, tract_size(len(y))))
    u = t[proj.order]
    field, _ = tangent(g, u, proj.scores)
    V = flip * proj.inverse_rows(field @ proj.axes.T)
    sign, tests, w = orientation(g, u, proj, None, None, V)
    assert sign == flip and w["velocity"] > .999
    prior = np.linalg.qr(rng.normal(size=(d, d)))[0]
    p1 = project(x @ prior)
    e = velocity_evidence(V @ prior, tangent(g, u, p1.scores)[0], p1)
    assert e.sign == flip and e.weight(n) > .999
    noise = proj.inverse_rows(g.p @ rng.normal(size=V.shape))
    assert velocity_evidence(noise, field, proj).weight(n) == 0.0
    assert orientation(g, u, proj, None, None, np.zeros_like(V))[0] == 0
    assert orientation(g, u, proj, u, None, None)[0] == 1
    assert orientation(g, u, proj, None, u, None)[0] == -1
