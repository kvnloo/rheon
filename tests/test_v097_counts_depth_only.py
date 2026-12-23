"""Regression tests for v0.9.7: counts= drives compositional depth-null abstention only."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

import rheon
from rheon import Rheon, shannon_transcriptional_entropy


def test_counts_alone_does_not_auto_orient_and_matches_unrooted():
    """Passing counts= without root/potency_prior keeps orientation_identifiable_=False and matches fit(X)."""
    rng = np.random.default_rng(202607)
    n, g = 700, 300
    t = rng.uniform(0.0, 1.0, n)
    q_mat, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) @ q_mat.T + rng.normal(0.0, 0.04, (n, 15))
    p = np.zeros((n, g), dtype=np.float64)
    for i in range(n):
        k_act = int(round(220 - 180 * t[i]))
        p[i, :k_act] = 1.0 / k_act
    C = sp.csr_matrix(rng.poisson(2000.0 * p).astype(np.float32))

    m_plain = Rheon(device="cpu", random_state=0).fit(X)
    m_cnt = Rheon(device="cpu", random_state=0).fit(X, counts=C)
    assert m_cnt.abstained_ is False
    assert m_cnt.orientation_identifiable_ is False
    assert all(not c.get("orientation_identifiable", False) for c in m_cnt.components_)
    assert float(np.nanmax(np.abs(m_cnt.pseudotime_ - m_plain.pseudotime_))) < 1e-12

    pot = shannon_transcriptional_entropy(C)
    assert rheon.shannon_transcriptional_entropy is shannon_transcriptional_entropy
    m_exp = Rheon(device="cpu", random_state=0).fit(X, counts=C, potency_prior=pot)
    assert m_exp.orientation_identifiable_ is True
    assert float(spearmanr(t, m_exp.pseudotime_)[0]) > 0.90


def test_counts_alone_still_abstains_on_poisson_and_binary_rising_depth_nulls():
    """counts= continues to reject 20x Poisson and 20x/50x binary 0/1 rising-depth nulls cleanly."""
    rng = np.random.default_rng(202608)
    n, g = 500, 300
    p_g = rng.dirichlet(np.full(g, 0.5))

    L20 = np.geomspace(500.0, 10000.0, n)
    C20 = rng.poisson(L20[:, None] * p_g[None, :]).astype(np.float64)
    Xc = np.log1p(1e4 * C20 / C20.sum(axis=1, keepdims=True))
    Xc -= Xc.mean(0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pca = U[:, :20] * s[:20]
    assert Rheon(device="cpu", random_state=0).fit(X_pca, counts=C20).abstained_ is True

    for fold in (20.0, 50.0):
        Lb = np.geomspace(150.0, 150.0 * fold, n)
        B = (rng.poisson(Lb[:, None] * p_g[None, :]) > 0).astype(np.float32)
        Bc = B - B.mean(axis=0, keepdims=True)
        Ub, sb, _ = np.linalg.svd(Bc, full_matrices=False)
        Xb = (Ub[:, :20] * sb[:20]).astype(np.float64)
        assert Rheon(device="cpu", random_state=0).fit(Xb, counts=B).abstained_ is True
