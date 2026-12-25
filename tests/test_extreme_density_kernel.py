"""Verify additive-variance Gaussian kernel prevents sub-epsilon ghost edges at extreme density ratios."""
from __future__ import annotations

import numpy as np

from rheon.graph import neighborhood, transport


def test_extreme_density_ratio_has_no_sub_epsilon_ghost_edges():
    rng = np.random.default_rng(153)
    # Dense core of radius ~1e-6 beside sparse halo of radius ~1e2 (1e8:1 scale ratio!)
    core = rng.normal(0.0, 1e-6, size=(80, 4))
    halo = rng.normal(0.0, 1e2, size=(40, 4))
    x = np.vstack([core, halo])
    loc = neighborhood(x, device="cpu")
    tr = transport(x, loc)
    assert np.all(np.isfinite(tr.degree)) and np.all(tr.degree > 0.0)
    assert np.all(np.isfinite(tr.p.data))
    # Every directed/bridge edge weight stays well above machine epsilon (additive variance bounds cost <= 2)
    assert float(tr.weight.data.min()) > 1e-6
    assert float(tr.p.data.min()) > 1e-6
    row_sums = np.asarray(tr.p.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)
