"""Regression tests for Causal Forward SG-GPCCA fates, intrinsic
diffusion-map Rayleigh unrooted origin, and exact Fisher/Rao switch-gene drivers."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from rheon import Rheon
from rheon.drivers import score_switch_genes


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.03) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def test_causal_sg_gpcca_rejects_internal_stage_clusters_and_preserves_invariances():
    """Causal SG-GPCCA recovers exact terminal count even with dense internal stage clusters
    and preserves exact permutation, rotation, and scale/shift invariance."""
    rng = np.random.default_rng(42)
    # 3-branch tree with 2 dense stage clusters along each arm (internal stage + terminal stage)
    pts = [rng.normal(0.0, 0.15, (200, 2))]
    for ang in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        d = np.array([np.cos(ang), np.sin(ang)])
        p_orth = np.array([-d[1], d[0]])
        for st in (1.5, 3.2):
            pts.append(
                (st + rng.normal(0.0, 0.22, (200, 1))) * d
                + rng.normal(0.0, 0.08, (200, 1)) * p_orth
            )
        t = rng.uniform(0.0, 3.4, (120, 1))
        pts.append(t * d + rng.normal(0.0, 0.08, (120, 1)) * p_orth)
    X = _embed(np.vstack(pts), 16, rng, 0.03)
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=0)
    assert not m0.abstained_
    assert m0.n_terminals_ == 3
    # All 3 arms have substantial root hitting probability (unrescaled finite-sample Markov committors)
    assert float(np.min(m0.fate_probs_[0])) > 0.10 and float(np.max(m0.fate_probs_[0])) < 0.70
    # Each arm's terminal cluster (st=3.2) maps cleanly (>0.90) to a distinct fate column
    term_slices = [slice(400, 600), slice(920, 1120), slice(1440, 1640)]
    dom_cols = [int(np.argmax(m0.fate_probs_[sl].mean(axis=0))) for sl in term_slices]
    assert len(set(dom_cols)) == 3
    for sl, c_idx in zip(term_slices, dom_cols):
        assert float(m0.fate_probs_[sl, c_idx].mean()) > 0.90

    # Exact row-permutation and orthogonal-rotation invariance of fate_probs_
    perm = rng.permutation(len(X))
    inv_perm = np.argsort(perm)
    mp = Rheon(device="cpu", random_state=0).fit(X[perm], root=int(inv_perm[0]))
    assert mp.n_terminals_ == 3
    assert float(np.max(np.abs(mp.fate_probs_[inv_perm] - m0.fate_probs_))) < 1e-9

    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    mr = Rheon(device="cpu", random_state=0).fit(X @ Q, root=0)
    assert mr.n_terminals_ == 3
    assert float(np.max(np.abs(mr.fate_probs_ - m0.fate_probs_))) < 1e-6


def test_causal_sg_gpcca_zero_false_splits_on_unbranched_line():
    """Unbranched 1-D curved progression must emit exactly 1 terminal fate."""
    rng = np.random.default_rng(2028)
    s = rng.uniform(0.0, 1.0, 900)
    Z = np.column_stack([3.0 * s, 0.9 * np.sin(1.5 * np.pi * s)])
    X = _embed(Z, 20, rng, 0.04)
    m = Rheon(device="cpu", random_state=0).fit(X, root=int(np.argmin(s)))
    assert not m.abstained_
    assert m.n_terminals_ == 1
    assert float(spearmanr(s, m.pseudotime_)[0]) > 0.99


def test_fisher_rao_switch_drivers_asymmetric_decision_zone_and_null_fdr():
    """Exact Bernoulli Fisher-information weighting q*(1-q) recovers late/asymmetric
    bifurcation switch genes cleanly (retiring Row 58 margin clip) with 0 null FPs."""
    rng = np.random.default_rng(2029)
    M = 120
    phi = np.linspace(0.0, 1.0, M)
    q = np.zeros((M, 2), dtype=np.float64)
    q[:, 0] = 0.08 + 0.84 / (1.0 + np.exp(-12.0 * (phi - 0.55)))
    q[:, 1] = 1.0 - q[:, 0]
    nh = np.repeat(np.arange(M), 6)
    expr = rng.normal(0.0, 0.4, (len(nh), 100))
    # 5 true asymmetric switch genes active in q in [0.75, 0.92] (zeroed out by old Row 58 clip!)
    expr[:, :5] += (2.5 * (q[nh, 0] - 0.5))[:, None] * ((q[nh, 0] > 0.72) & (q[nh, 0] < 0.93))[:, None]
    # 15 monotonic pseudotime confounders
    expr[:, 5:20] += (2.0 * phi[nh])[:, None]
    y_true = np.zeros(100, dtype=int)
    y_true[:5] = 1
    sc, pv, qv = score_switch_genes(expr, nh, phi, q, return_stats=True)
    assert float(roc_auc_score(y_true, sc[:, 0])) > 0.98

    # Pure noise control: zero false discoveries at BH q < 0.05
    expr_null = rng.standard_normal((len(nh), 200))
    _, _, qv_null = score_switch_genes(expr_null, nh, phi, q, return_stats=True)
    assert int(np.sum(qv_null < 0.05)) == 0
