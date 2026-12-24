"""Regression tests for v0.10.0: per-component isolation, branchpoints, save/load velocity,
duplicate-row invariance, unbranched half-circle single fate, input validation, and O(n) driver_genes."""
from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr

from rheon import Rheon, project_velocity_to_embedding, score_switch_genes


def test_positional_init_and_unbranched_half_circle_single_fate():
    m0 = Rheon("cpu")
    assert m0.device == "cpu"

    th = np.linspace(0.0, np.pi, 100)
    Xh = np.column_stack([np.cos(th), np.sin(th)])
    mh = Rheon("cpu").fit(Xh, root=0)
    assert not mh.abstained_
    assert mh.n_fates_ == 1
    assert len(mh.terminals_) == 1
    assert mh.pseudotime_[99] > 0.95


def test_per_component_certification_and_isolation():
    rng = np.random.default_rng(5)
    s = np.linspace(0.0, 1.0, 300)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X_arc = np.column_stack([4.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (300, 12))
    blob = rng.normal(0.0, 0.3, (300, 12)) + np.r_[np.zeros(4), 25.0, np.zeros(7)]

    for extra in (blob, np.full((80, 12), 20.0)):
        Y = np.vstack([X_arc, extra])
        m = Rheon("cpu").fit(Y)
        assert not m.abstained_
        assert len(m.components_) == 2
        assert bool(np.all(~m.is_static_[:300]))
        assert bool(np.all(m.is_static_[300:]))
        assert bool(np.all(np.isfinite(m.pseudotime_[:300])))
        assert bool(np.all(np.isnan(m.pseudotime_[300:])))

        mr = Rheon("cpu").fit(Y, root=0)
        assert float(spearmanr(s, mr.pseudotime_[:300]).statistic) > 0.99
        assert bool(np.all(np.isnan(mr.pseudotime_[300:])))
        assert bool(np.all(np.isnan(mr.root_distance_[300:])))


def test_branchpoints_and_save_load_velocity_parity():
    rng = np.random.default_rng(7)
    t1 = rng.uniform(0.0, 1.0, 200)
    t2 = rng.uniform(0.0, 1.0, 200)
    Zy = np.vstack([
        np.column_stack([2.0 * t1, np.where(t1 > 0.4, 2.0 * (t1 - 0.4), 0.0)]),
        np.column_stack([2.0 * t2, np.where(t2 > 0.4, -2.0 * (t2 - 0.4), 0.0)]),
    ])
    Qy, _ = np.linalg.qr(rng.standard_normal((10, 2)))
    Xy = Zy @ Qy.T + rng.normal(0.0, 0.06, (400, 10))

    my = Rheon("cpu").fit(Xy, root=0)
    assert not my.abstained_
    assert my.n_fates_ >= 2
    assert len(my.branchpoints_) >= 1

    v_before = project_velocity_to_embedding(my, Zy)
    assert np.isfinite(v_before).all() and float(np.abs(v_before).max()) > 1e-4
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "rheon_model.npz")
        my.save(fp)
        loaded = Rheon.load(fp)
    v_after = project_velocity_to_embedding(loaded, Zy)
    assert float(np.max(np.abs(v_before - v_after))) <= 1e-12


def test_duplicate_row_prior_order_invariance():
    rng = np.random.default_rng(19)
    t = np.linspace(0.0, 1.0, 180)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    X = np.column_stack([3.0 * t, np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (180, 8))
    X_dup = np.vstack([X, X[:20]])
    t_dup = np.linspace(0.0, 1.0, len(X_dup))

    pvals = []
    for sd in range(4):
        perm = np.random.default_rng(sd).permutation(len(X_dup))
        m = Rheon("cpu").fit(X_dup[perm], time_labels=t_dup[perm])
        pvals.append(float(m.orientation_pvalues_.get("time", -1.0)))
    assert max(pvals) - min(pvals) <= 1e-12


def test_mixed_cell_size_depth_ramp_null():
    """Mixed cell sizes (0.5-4x) x rising sequencing depth (2-10x) on pure compositional counts must abstain."""
    for sd in range(5):
        rng = np.random.default_rng(6100 + sd)
        n, g = 400, 120
        p_gene = rng.lognormal(0.0, 1.5, size=g)
        p_gene /= p_gene.sum()
        cell_size = rng.uniform(0.5, 4.0, size=n)
        depth_ramp = np.linspace(2.0, 10.0, n)
        lib = 500.0 * cell_size * depth_ramp
        counts = rng.poisson(lib[:, None] * p_gene[None, :]).astype(np.float64)
        X_norm = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Rheon("cpu").fit(X_norm, counts=counts)
        assert m.abstained_, f"Mixed cell-size depth ramp seed {sd} falsely certified!"


def test_fractional_counts_and_single_cell_transform():
    """Fractional non-integer denoised counts warn cleanly without crash, and N=1 transform works."""
    rng = np.random.default_rng(7900)
    t = np.linspace(0.0, 1.0, 200)
    Q, _ = np.linalg.qr(rng.standard_normal((10, 2)))
    X = np.column_stack([3.5 * t, np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (200, 10))
    p_gene = rng.lognormal(0.0, 1.2, size=80)
    p_gene /= p_gene.sum()
    raw_c = rng.poisson(1000.0 * p_gene[None, :], size=(200, 80)).astype(np.float64)
    frac_c = np.maximum(0.0, raw_c - rng.uniform(0.05, 0.45, size=raw_c.shape))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = Rheon("cpu").fit(X, root=0, counts=frac_c)
    assert not m.abstained_
    assert m.count_mode_ == "unrecoverable"
    assert any("unrecoverable" in str(w.message).lower() or "counts" in str(w.message).lower() for w in rec)
    q1 = m.transform(X[:1])
    assert q1["pseudotime"].shape == (1,) and np.isfinite(q1["pseudotime"][0])
    assert q1["root_distance"].shape == (1,) and np.isfinite(q1["root_distance"][0])
    assert q1["p_id"].shape == (1,) and 0.0 <= float(q1["p_id"][0]) <= 1.0


def test_input_shape_and_non_integer_root_validation():
    """Mismatched counts/velocity_prior/time_labels/potency_prior rows and non-integer roots raise ValueError."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((120, 8))
    C_hi = rng.poisson(3.0, size=(200, 20))
    C_lo = rng.poisson(3.0, size=(80, 20))
    V_hi = rng.standard_normal((200, 8))
    V_lo = rng.standard_normal((80, 8))
    V_bad_col = rng.standard_normal((120, 5))

    with pytest.raises(ValueError, match="rows"):
        Rheon("cpu").fit(X, counts=C_hi)
    with pytest.raises(ValueError, match="rows"):
        Rheon("cpu").fit(X, counts=C_lo)
    with pytest.raises(ValueError, match="shape"):
        Rheon("cpu").fit(X, velocity_prior=V_hi)
    with pytest.raises(ValueError, match="shape"):
        Rheon("cpu").fit(X, velocity_prior=V_lo)
    with pytest.raises(ValueError, match="shape"):
        Rheon("cpu").fit(X, velocity_prior=V_bad_col)
    with pytest.raises(ValueError, match="length"):
        Rheon("cpu").fit(X, time_labels=np.zeros(80))
    with pytest.raises(ValueError, match="length"):
        Rheon("cpu").fit(X, potency_prior=np.zeros(200))
    for bad_root in ([0.7], 0.7, np.array([1.2, 2.5]), True, False):
        with pytest.raises(ValueError):
            Rheon("cpu").fit(X, root=bad_root)


def test_driver_genes_blockwise_exact_parity_and_validation():
    """Block-wise score_switch_genes matches dense N x N Nadaraya-Watson exactly and validates expr rows."""
    rng = np.random.default_rng(123)
    n, G, K = 320, 40, 2
    phi = np.linspace(0.0, 1.0, n)
    branch = rng.choice([-1.0, 1.0], size=n)
    q0 = 1.0 / (1.0 + np.exp(-3.0 * branch * phi))
    F = np.column_stack([q0, 1.0 - q0])
    expr = rng.normal(0.0, 1.0, (n, G))
    expr[:, 0] += 3.0 * branch * phi

    # Block-wise implementation
    scores, pvals, qvals = score_switch_genes(expr, np.arange(n, dtype=np.int64), phi, F, return_stats=True)
    # Dense reference computation for exact numerical parity
    Gv = (expr - expr.mean(axis=0, keepdims=True)) / (np.std(expr, axis=0, keepdims=True) + 1e-8)
    dz = F * (1.0 - F)
    w_dz = dz / dz.sum(axis=0, keepdims=True)
    phi_diff2 = (phi[:, None] - phi[None, :]) ** 2
    ref_scores = np.zeros((G, K))
    for k in range(K):
        wk = w_dz[:, k]
        n_eff = float((wk.sum() ** 2) / max(float((wk ** 2).sum()), 1e-12))
        mu = float(np.sum(wk * phi))
        sd = np.sqrt(max(float(np.sum(wk * ((phi - mu) ** 2))), 0.0))
        h = max(1.06 * sd * (max(n_eff, 1.0) ** (-0.2)), 1e-6)
        Kk = np.exp(-0.5 * phi_diff2 / (h * h)) * wk[None, :]
        Kk /= np.maximum(Kk.sum(axis=1, keepdims=True), 1e-30)
        G_perp = Gv - Kk @ Gv
        q_perp = F[:, k] - Kk @ F[:, k]
        gp = G_perp - np.sum(wk[:, None] * G_perp, axis=0, keepdims=True)
        qp = q_perp - float(np.sum(wk * q_perp))
        ref_scores[:, k] = ((wk * qp) @ gp) / np.sqrt(float(np.sum(wk * (qp ** 2))) + 1e-12)

    np.testing.assert_allclose(scores, ref_scores, rtol=0.0, atol=1e-12)
    assert np.isfinite(pvals).all() and np.isfinite(qvals).all()
    assert scores[0, 0] > 0.5
    # Verify Rheon.driver_genes validates expr row count cleanly
    t = np.linspace(0.0, 1.0, 120)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    X = np.column_stack([3.0 * t, np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (120, 8))
    m = Rheon("cpu").fit(X, root=0)
    with pytest.raises(ValueError, match="rows"):
        m.driver_genes(rng.normal(0.0, 1.0, (80, 10)))
