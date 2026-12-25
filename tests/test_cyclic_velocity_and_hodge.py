"""Regression tests for circulating Hodge velocity, loop-with-exit-branch flow,
multi-component loop orientation, factored Velocity hand-offs (>64 MiB),
expression-shaped velocity noise calibration, and switch-gene edge cases."""
from __future__ import annotations

import os
import sys
import tempfile
import warnings

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from rheon import Rheon, driver_table, embed_anndata, project_velocity_to_embedding
from rheon.drivers import score_switch_genes
from rheon.field import Velocity


def _make_ring(n: int = 400, d: int = 12, noise: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0.0, 2.0 * np.pi, n)
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    T = np.column_stack([-np.sin(th), np.cos(th)])
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    X = Z @ Q.T + rng.normal(0.0, noise, (n, d))
    V_true = T @ Q.T
    return X, V_true, th


def test_unrooted_closed_ring_circulating_velocity():
    X, V_true, _ = _make_ring(n=400, d=12, noise=0.05, seed=0)
    m = Rheon(device="cpu", random_state=0).fit(X)
    assert m.n_cycles_ == 1
    assert not m.abstained_
    v = np.asarray(m.velocity_)
    dots = np.einsum("ij,ij->i", v, V_true)
    cos = dots / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(V_true, axis=1), 1e-30)
    assert abs(float(np.mean(cos))) >= 0.95
    sgn = 1.0 if float(np.mean(cos)) >= 0.0 else -1.0
    assert float(np.mean(sgn * cos > 0.0)) >= 0.99


def test_exact_regular_loop_nonzero_velocity():
    n = 200
    th = 2.0 * np.pi * np.arange(n) / n
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    T = np.column_stack([-np.sin(th), np.cos(th)])
    X = np.hstack([Z, np.zeros((n, 4))])
    V = np.hstack([T, np.zeros((n, 4))])
    for vp in (None, V):
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=vp)
        assert m.n_cycles_ == 1
        sp = np.linalg.norm(m.velocity_[:, :2], axis=1)
        assert float(np.median(sp)) > 0.05
        cos = float(np.mean((m.velocity_[:, :2] * T).sum(1) / np.maximum(sp, 1e-30)))
        if vp is not None:
            assert m.vel_prior_weight_ > 0.95 and cos > 0.99
        else:
            assert abs(cos) > 0.99


def test_circulating_velocity_prior_orientation_and_save_load():
    X, V_true, _ = _make_ring(n=400, d=12, noise=0.05, seed=3)
    rng = np.random.default_rng(7)
    emb = X[:, :2]
    for sgn in (1.0, -1.0):
        V_prior = sgn * V_true + rng.normal(0.0, 0.1, X.shape)
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V_prior)
        assert m.n_cycles_ == 1
        assert m.circulation_identifiable_ is True
        assert m.vel_prior_weight_ >= 0.90
        v = np.asarray(m.velocity_)
        cos = float(np.mean(np.einsum("ij,ij->i", v, sgn * V_true) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)))
        assert cos >= 0.93
        v_emb = project_velocity_to_embedding(m, emb)
        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "cyc.npz")
            m.save(fp)
            m2 = Rheon.load(fp)
            v_emb2 = project_velocity_to_embedding(m2, emb)
            assert np.max(np.abs(v_emb - v_emb2)) < 1e-12


def test_two_loops_with_circulating_prior_and_ring_plus_blob():
    rng = np.random.default_rng(0)
    n, d = 300, 10
    th1, th2 = rng.random(n) * 2 * np.pi, rng.random(n) * 2 * np.pi
    X1 = np.zeros((n, d)); X1[:, 0] = 2 * np.cos(th1); X1[:, 1] = 2 * np.sin(th1)
    X2 = np.zeros((n, d)); X2[:, 0] = 2 * np.cos(th2) + 20.0; X2[:, 1] = 2 * np.sin(th2)
    T1 = np.zeros((n, d)); T1[:, 0] = -np.sin(th1); T1[:, 1] = np.cos(th1)
    T2 = np.zeros((n, d)); T2[:, 0] = -np.sin(th2); T2[:, 1] = np.cos(th2)
    X = np.vstack([X1, X2]) + rng.normal(0.0, 0.04, (2 * n, d))
    for s1, s2 in ((1.0, -1.0), (-1.0, 1.0)):
        V = np.vstack([s1 * T1, s2 * T2]) + rng.normal(0.0, 0.08, (2 * n, d))
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
        assert m.n_cycles_ == 2
        pv = project_velocity_to_embedding(m, X[:, :2])
        for sl, Tref, sgn in ((slice(0, n), T1, s1), (slice(n, 2 * n), T2, s2)):
            v_c = m.velocity_[sl]
            c_v = float(np.mean(np.sum(v_c * (sgn * Tref), axis=1) / np.maximum(np.linalg.norm(v_c, axis=1), 1e-30)))
            c_p = float(np.mean(np.sum(pv[sl] * (sgn * Tref[:, :2]), axis=1) / np.maximum(np.linalg.norm(pv[sl], axis=1), 1e-30)))
            assert c_v > 0.93 and c_p > 0.95

    # Ring + static cluster: velocity_ and project_velocity_to_embedding must agree with or without prior
    blob = rng.normal(0.0, 0.3, (200, d)) + np.r_[20.0, np.zeros(d - 1)]
    Xr = np.vstack([X1 + rng.normal(0.0, 0.04, (n, d)), blob])
    for vp in (None, np.vstack([T1, np.zeros((200, d))])):
        m = Rheon(device="cpu", random_state=0).fit(Xr, velocity_prior=vp)
        pv = project_velocity_to_embedding(m, Xr[:, :2])
        agree = float(np.mean(np.sum(m.velocity_[:n, :2] * pv[:n], axis=1) / np.maximum(
            np.linalg.norm(m.velocity_[:n, :2], axis=1) * np.linalg.norm(pv[:n], axis=1), 1e-30
        )))
        assert agree > 0.99


def test_loop_with_exit_branch_preserves_end_state_and_branch_velocity():
    rng = np.random.default_rng(1)
    n_r, n_t, L, d = 400, 150, 5.0, 10
    th = rng.random(n_r) * 2.0 * np.pi
    u = np.sort(rng.random(n_t))
    X = np.zeros((n_r + n_t, d))
    X[:n_r, 0] = 2.0 * np.cos(th); X[:n_r, 1] = 2.0 * np.sin(th)
    X[n_r:, 0] = 2.0 + L * u
    X += rng.normal(0.0, 0.05, X.shape)
    m = Rheon(device="cpu", random_state=0).fit(X)
    assert m.n_cycles_ == 1 and m.n_fates_ >= 1
    far_tail = (np.arange(len(X)) >= n_r) & (X[:, 0] > 2.0 + 0.8 * L)
    assert any(far_tail[i] for i in m.terminals_)
    v_t = m.velocity_[n_r:]
    cos_tail = abs(float(np.mean(v_t[:, 0] / np.maximum(np.linalg.norm(v_t, axis=1), 1e-30))))
    assert cos_tail >= 0.70


def test_converging_flow_on_closed_outline_no_false_circulation():
    rng = np.random.default_rng(1006)
    n, d = 500, 12
    phi = float(np.random.default_rng(906).random() * 2.0 * np.pi)
    th = rng.random(n) * 2.0 * np.pi
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    tan = np.column_stack([-np.sin(th), np.cos(th)])
    delta = (th - phi + np.pi) % (2.0 * np.pi) - np.pi
    V2 = -np.sign(delta)[:, None] * tan
    Q, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.04, (n, d))
    V = V2 @ Q.T + rng.normal(0.0, 0.1, (n, d))
    m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
    assert m.orientation_weights_.get("velocity_circular", 0.0) == 0.0
    assert m.n_fates_ >= 1


def test_smoothed_noise_velocity_prior_isotropic_and_expression_shaped():
    fp_iso = 0
    fp_expr = 0
    for s in range(6):
        rng = np.random.default_rng(s)
        th = rng.random(300) * 2.0 * np.pi
        X = np.zeros((300, 20)); X[:, 0] = 2 * np.cos(th); X[:, 1] = 2 * np.sin(th)
        X += rng.normal(0.0, 0.05, X.shape)
        nb = NearestNeighbors(n_neighbors=15).fit(X).kneighbors(return_distance=False)
        N_iso = rng.normal(size=X.shape)
        m_iso = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=N_iso[nb].mean(1))
        fp_iso += int(m_iso.vel_prior_weight_ > 0.0)
        N_expr = rng.normal(size=X.shape) * X.std(0)
        m_expr = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=N_expr[nb].mean(1))
        fp_expr += int(m_expr.vel_prior_weight_ > 0.0)
    assert fp_iso == 0
    assert fp_expr <= 1


def test_factored_velocity_partial_static_and_embed_anndata_above_64mib():
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(1)
    n_arc, n_blob, d = 400, 400, 10600  # 800 * 10600 * 8 = 67.8 MB > 64 MiB
    t = np.sort(rng.random(n_arc))
    X = rng.normal(0.0, 0.02, (n_arc + n_blob, d))
    X[:n_arc, 0] += 5.0 * t
    X[:n_arc, 1] += 2.0 * np.sin(np.pi * t)
    X[n_arc:, :2] += np.array([6.8, -0.6]) + rng.normal(0.0, 0.3, (n_blob, 2))
    m = Rheon(device="cpu", random_state=0).fit(X, root=0)
    assert isinstance(m.velocity_, Velocity)
    assert np.any(m.is_static_) and np.any(~m.is_static_)
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "fac.npz")
        m.save(fp)
        m2 = Rheon.load(fp)
        assert isinstance(m2.velocity_, Velocity)
        assert np.max(np.abs(m.velocity_[:5] - m2.velocity_[:5])) < 1e-13

        adata = ad.AnnData(X=np.zeros((len(X), 4)))
        adata.obsm["X_rep"] = X
        adata, m_ad = embed_anndata(adata, use_rep="X_rep", root=0, device="cpu")
        assert isinstance(m_ad.velocity_, Velocity)
        assert "rheon_velocity_left" in adata.obsm and "rheon_velocity_right" in adata.uns
        h5 = os.path.join(td, "fac.h5ad")
        adata.write_h5ad(h5)
        adata2 = ad.read_h5ad(h5)
        assert adata2.obsm["rheon_velocity_left"].shape == adata.obsm["rheon_velocity_left"].shape


def test_driver_table_without_pandas_and_exact_fit_switch_gene():
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 1.0, 120)
    sgn = np.where(np.arange(120) % 2 == 0, 1.0, -1.0)
    p0 = 0.5 + 0.4 * t * sgn
    P = np.column_stack([p0, 1.0 - p0])
    Y_ex = np.column_stack([P[:, 0], np.zeros(120)])
    _, pv, _ = score_switch_genes(Y_ex, np.arange(120), t, P, return_stats=True)
    assert pv[0, 0] == 0.0 and pv[1, 0] == 1.0

    orig_pd = sys.modules.get("pandas")
    sys.modules["pandas"] = None
    try:
        out = driver_table(rng.normal(size=(120, 8)), [f"g{i}" for i in range(8)], 4, t, P)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"gene", "score", "pvalue", "qvalue"}
        assert len(out["gene"]) == 4
    finally:
        if orig_pd is not None:
            sys.modules["pandas"] = orig_pd
        else:
            sys.modules.pop("pandas", None)


def test_loop_with_exit_branch_and_measured_velocity_unrooted_and_rooted():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    n_r, n_t, L, d = 450, 150, 5.0, 10
    th = rng.random(n_r) * 2.0 * np.pi
    u = np.sort(rng.random(n_t))
    X = np.zeros((n_r + n_t, d))
    X[:n_r, 0] = 2.0 * np.cos(th); X[:n_r, 1] = 2.0 * np.sin(th)
    X[n_r:, 0] = 2.0 + L * u
    V_true = np.zeros((n_r + n_t, d))
    V_true[:n_r, 0] = -np.sin(th); V_true[:n_r, 1] = np.cos(th)
    V_true[n_r:, 0] = 1.0
    X_obs = X + rng.normal(0.0, 0.05, X.shape)
    V_obs = V_true + rng.normal(0.0, 0.10, V_true.shape)
    tail = np.arange(len(X)) >= n_r
    far = tail & (X_obs[:, 0] > 2.0 + 0.8 * L)

    # Unrooted loop + exit branch + measured velocity
    m = Rheon(device="cpu", random_state=0).fit(X_obs, velocity_prior=V_obs)
    assert m.n_cycles_ == 1 and m.orientation_identifiable_ is True
    assert any(far[i] for i in m.terminals_)
    assert float(spearmanr(m.pseudotime_[tail], u).statistic) > 0.95
    v = np.asarray(m.velocity_)
    cos_r = float(np.mean(np.sum(v[~tail] * V_true[~tail], axis=1) / np.maximum(np.linalg.norm(v[~tail], axis=1), 1e-30)))
    cos_t = float(np.mean(np.sum(v[tail] * V_true[tail], axis=1) / np.maximum(np.linalg.norm(v[tail], axis=1), 1e-30)))
    assert cos_r > 0.95 and cos_t > 0.70

    # Rooted loop + exit branch + measured velocity
    root = int(np.argmin(X_obs[:n_r, 0]))
    mr = Rheon(device="cpu", random_state=0).fit(X_obs, velocity_prior=V_obs, root=root)
    assert mr.n_cycles_ == 1 and any(far[i] for i in mr.terminals_)
    vr = np.asarray(mr.velocity_)
    pv = project_velocity_to_embedding(mr, X_obs[:, :2])
    cos_tr = float(np.mean(np.sum(vr[tail] * V_true[tail], axis=1) / np.maximum(np.linalg.norm(vr[tail], axis=1), 1e-30)))
    cos_pr = float(np.mean(np.sum(pv[tail] * V_true[tail, :2], axis=1) / np.maximum(np.linalg.norm(pv[tail], axis=1), 1e-30)))
    assert cos_tr > 0.75 and cos_pr > 0.80


def test_converging_flow_velocity_does_not_circulate():
    rng = np.random.default_rng(1002)
    n, d = 500, 12
    phi = float(np.random.default_rng(902).random() * 2.0 * np.pi)
    th = rng.random(n) * 2.0 * np.pi
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    tan = np.column_stack([-np.sin(th), np.cos(th)])
    delta = (th - phi + np.pi) % (2.0 * np.pi) - np.pi
    V2 = -np.sign(delta)[:, None] * tan
    Q, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.04, (n, d))
    V = V2 @ Q.T + rng.normal(0.0, 0.1, (n, d))
    m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
    v = np.asarray(m.velocity_)
    tan_d = tan @ Q.T
    c = np.sum(v * tan_d, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)
    assert max(float(np.mean(c > 0)), float(np.mean(c < 0))) < 0.90


def test_uneven_density_loop_and_slowing_arc_velocity_power():
    # 7:1 uneven-density loop accepts true circulating velocity
    rng = np.random.default_rng(51)
    n = 500
    th = rng.vonmises(0.0, 1.0, n)
    X = np.zeros((n, 10)); X[:, 0] = 2.0 * np.cos(th); X[:, 1] = 2.0 * np.sin(th)
    V = np.zeros_like(X); V[:, 0] = -np.sin(th); V[:, 1] = np.cos(th)
    m = Rheon(device="cpu", random_state=0).fit(X + rng.normal(0.0, 0.05, X.shape), velocity_prior=V + rng.normal(0.0, 0.1, X.shape))
    assert m.n_cycles_ == 1
    assert m.orientation_weights_.get("velocity_circular", 0.0) > 0.0
    v = np.asarray(m.velocity_)
    assert float(np.mean(np.sum(v * V, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-30))) > 0.90

    # Small n=60 slowing arc accepts true directional velocity
    rng2 = np.random.default_rng(7)
    t = np.sort(rng2.random(60))
    speed = np.exp(-2.5 * t)
    Xa = np.zeros((60, 10)); Xa[:, 0] = 6.0 * t; Xa[:, 1] = 2.0 * np.sin(np.pi * t)
    Va = np.zeros_like(Xa); Va[:, 0] = 6.0 * speed; Va[:, 1] = 2.0 * np.pi * np.cos(np.pi * t) * speed
    ma = Rheon(device="cpu", random_state=0).fit(Xa + rng2.normal(0.0, 0.05, Xa.shape), velocity_prior=Va + rng2.normal(0.0, 0.1, Xa.shape))
    assert ma.orientation_weights_.get("velocity", 0.0) > 0.0


def test_two_loops_reoriented_growth_rate_matches_velocity_divergence():
    from rheon.geometry import project
    from rheon.graph import Transfer, neighborhood
    from rheon.orientation import circular_step_stats, circular_tangent
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    parts = []
    for i in range(2):
        th = rng.uniform(0.0, 2.0 * np.pi, 350)
        th = th + 0.6 * np.sin(th)
        Z = np.zeros((350, 10)); Z[:, 0] = 2.0 * np.cos(th) + 12.0 * i; Z[:, 1] = 2.0 * np.sin(th)
        parts.append(Z + rng.normal(0.0, 0.04, Z.shape))
    X_all = np.vstack(parts) @ Q
    m = Rheon(device="cpu", random_state=0).fit(X_all)
    assert len(m._vel_graphs) == 2
    for vg in m._vel_graphs:
        ix = vg["orig_idx"]
        g = Transfer(None, vg["p"], None, None, None)
        _, e2, _, _ = circular_step_stats(g, vg["cyc_phase"])
        lw = vg["loop_weight"]
        rms = float(np.sqrt(np.dot(lw, e2) / np.sum(lw)))
        _, dr = circular_tangent(g, vg["cyc_phase"], np.zeros((len(ix), 1)))
        loc = neighborhood(project(X_all[ix]).metric(), device="cpu")
        dr_avg = loc.average(dr)
        want = np.empty(len(ix))
        want[vg["order"]] = dr_avg / rms
        corr = float(np.corrcoef(want, m.growth_rate_[ix])[0, 1])
        assert corr > 0.99


def test_merging_diamond_with_tail_preserves_full_loop_gradient_orientation():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(3)
    n_l, n_t, d = 500, 30, 10
    th = rng.random(n_l) * 2.0 * np.pi
    X = np.zeros((n_l + n_t, d))
    X[:n_l, 0] = 2.0 * np.cos(th); X[:n_l, 1] = 2.0 * np.sin(th)
    u = np.sort(rng.random(n_t))
    X[n_l:, 0] = 2.0 + 3.0 * u
    # Non-circulating flow from (-2, 0) along both arcs to (+2, 0) and out along the tail
    V = np.zeros_like(X)
    sgn = np.where(np.sin(th) >= 0.0, -1.0, 1.0)
    V[:n_l, 0] = -sgn * np.sin(th); V[:n_l, 1] = sgn * np.cos(th)
    V[n_l:, 0] = 1.0
    m = Rheon(device="cpu", random_state=0).fit(
        X + rng.normal(0.0, 0.04, X.shape),
        velocity_prior=V + rng.normal(0.0, 0.10, V.shape),
    )
    assert m.n_cycles_ == 0 and m.orientation_identifiable_ is True
    assert float(spearmanr(m.pseudotime_, X[:, 0]).statistic) > 0.85


def test_unequal_routes_on_closed_outline_never_certify_circulation():
    for frac in (0.25, 0.35):
        rng = np.random.default_rng(11 if frac == 0.25 else 22)
        n, d = 500, 10
        th = rng.random(n) * 2.0 * np.pi
        X = np.zeros((n, d)); X[:, 0] = 2.0 * np.cos(th); X[:, 1] = 2.0 * np.sin(th)
        cut = 2.0 * np.pi * frac
        # Flow from 0 to cut along BOTH the short arm (0 -> cut) and the long arm (2pi -> cut)
        sgn = np.where(th <= cut, 1.0, -1.0)
        V = np.zeros_like(X); V[:, 0] = -sgn * np.sin(th); V[:, 1] = sgn * np.cos(th)
        m = Rheon(device="cpu", random_state=0).fit(
            X + rng.normal(0.0, 0.10, X.shape),
            velocity_prior=V + rng.normal(0.0, 0.10, V.shape),
        )
        assert m.orientation_weights_.get("velocity_circular", 0.0) == 0.0
        v = np.asarray(m.velocity_)
        tan = np.zeros_like(X); tan[:, 0] = -np.sin(th); tan[:, 1] = np.cos(th)
        c = np.sum(v * tan, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        assert max(float(np.mean(c > 0)), float(np.mean(c < 0))) < 0.95


def test_scattered_loop_and_stray_cells_keep_continuous_orientation_identifiable():
    rng = np.random.default_rng(7)
    n, d = 500, 10
    th = rng.random(n) * 2.0 * np.pi
    X = np.zeros((n, d)); X[:, 0] = 2.0 * np.cos(th); X[:, 1] = 2.0 * np.sin(th)
    V = np.zeros_like(X); V[:, 0] = -np.sin(th); V[:, 1] = np.cos(th)
    # High scatter (0.25) producing dozens of lower-loop-weight cells still stays identifiable!
    m = Rheon(device="cpu", random_state=0).fit(
        X + rng.normal(0.0, 0.25, X.shape),
        velocity_prior=V + rng.normal(0.0, 0.10, V.shape),
    )
    assert m.n_cycles_ == 1 and m.circulation_identifiable_ is True
    assert m.orientation_weights_.get("velocity_circular", 0.0) > 0.0
    # Adding 4 stray cells outside a low-noise loop keeps orientation_identifiable_ True with zero cliff
    X_base = X + rng.normal(0.0, 0.04, X.shape)
    V_base = V + rng.normal(0.0, 0.10, V.shape)
    stray_X = np.zeros((4, d)); stray_X[:, 0] = np.linspace(2.4, 3.0, 4)
    stray_V = np.zeros((4, d))
    m_st = Rheon(device="cpu", random_state=0).fit(
        np.vstack([X_base, stray_X]),
        velocity_prior=np.vstack([V_base, stray_V]),
    )
    assert m_st.n_cycles_ == 1 and m_st.circulation_identifiable_ is True


def test_small_exit_branch_never_marks_backwards_pseudotime_identifiable(tmp_path):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(2)
    n_r, n_t, d = 400, 30, 10
    th = rng.random(n_r) * 2.0 * np.pi
    u = np.sort(rng.random(n_t))
    X = np.zeros((n_r + n_t, d))
    X[:n_r, 0] = 2.0 * np.cos(th); X[:n_r, 1] = 2.0 * np.sin(th)
    X[n_r:, 0] = 2.0 + 3.0 * u
    V = np.zeros_like(X)
    V[:n_r, 0] = -np.sin(th); V[:n_r, 1] = np.cos(th)
    V[n_r:, 0] = 1.0
    m = Rheon(device="cpu", random_state=0).fit(
        X + rng.normal(0.0, 0.04, X.shape),
        velocity_prior=V + rng.normal(0.0, 0.15, V.shape),
    )
    assert m.n_cycles_ == 1 and m.circulation_identifiable_ is True
    # If pseudotime is marked identifiable, it MUST run forward along the branch!
    rho_branch = float(spearmanr(m.pseudotime_[n_r:], u).statistic)
    assert not (m.orientation_identifiable_ and rho_branch < 0.0)
    # Verify save/load preserves circulation_identifiable_ identically
    fp = tmp_path / "loop_flag.npz"
    m.save(fp)
    m2 = Rheon.load(fp)
    assert m2.circulation_identifiable_ is True
    assert m2.orientation_identifiable_ == m.orientation_identifiable_


def test_balanced_symmetric_loop_relabeling_invariance():
    n, d = 240, 10
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    X = np.zeros((n, d)); X[:, 0] = 2.0 * np.cos(th); X[:, 1] = 2.0 * np.sin(th)
    # Exactly symmetric loop whose velocity reverses on two opposite 20% arcs (zero dipole)
    rev = ((th >= 0.0) & (th < 0.2 * np.pi)) | ((th >= np.pi) & (th < 1.2 * np.pi))
    sgn = np.where(rev, -1.0, 1.0)
    V = np.zeros_like(X); V[:, 0] = -sgn * np.sin(th); V[:, 1] = sgn * np.cos(th)
    pvals = []
    flags = []
    for shift in (0, 17, 63, 121):
        perm = np.roll(np.arange(n), shift)
        m = Rheon(device="cpu", random_state=0).fit(X[perm], velocity_prior=V[perm])
        pvals.append(float(m.orientation_pvalues_.get("velocity_circular", 1.0)))
        flags.append(bool(m.circulation_identifiable_))
    assert len(set(flags)) == 1 and flags[0] is False
    assert max(pvals) - min(pvals) <= 1e-12




def test_two_loops_averaged_growth_rate_tracks_true_density_gradient():
    from scipy.stats import spearmanr

    def _smooth(vals, th, w=0.3):
        K = np.exp((np.cos(th[:, None] - th[None, :]) - 1.0) / (w * w))
        return (K @ vals) / K.sum(axis=1)

    rng = np.random.default_rng(11)
    n, d, a = 350, 10, 1.2
    grid = np.linspace(0.0, 2.0 * np.pi, 20001)
    cdf = np.cumsum(np.exp(a * np.cos(grid)))
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    th1 = np.interp(rng.random(n), cdf, grid)
    th2 = np.interp(rng.random(n), cdf, grid)

    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X1 = np.zeros((n, d)); X1[:, 0] = 2.0 * np.cos(th1); X1[:, 1] = 2.0 * np.sin(th1)
    X2 = np.zeros((n, d)); X2[:, 0] = 2.0 * np.cos(th2) + 14.0; X2[:, 1] = 2.0 * np.sin(th2)
    T1 = np.zeros((n, d)); T1[:, 0] = -np.sin(th1); T1[:, 1] = np.cos(th1)
    T2 = np.zeros((n, d)); T2[:, 0] = -np.sin(th2); T2[:, 1] = np.cos(th2)
    X = (np.vstack([X1, X2]) + rng.normal(0.0, 0.04, (2 * n, d))) @ Q

    g_by_ori = {}
    for s1, s2 in ((1.0, -1.0), (-1.0, 1.0)):
        V = (np.vstack([s1 * T1, s2 * T2]) + rng.normal(0.0, 0.08, (2 * n, d))) @ Q
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
        assert m.n_cycles_ == 2
        g_by_ori[(s1, s2)] = m.growth_rate_.copy()
        for sl, th, sgn in ((slice(0, n), th1, s1), (slice(n, 2 * n), th2, s2)):
            # Density-adaptive step drift aligns with -sgn * d(log f)/dtheta = sgn * a * sin(theta).
            truth = sgn * (a * np.sin(th))
            rho_cell = float(spearmanr(m.growth_rate_[sl], truth).statistic)
            rho_sm = float(spearmanr(_smooth(m.growth_rate_[sl], th), truth).statistic)
            assert rho_cell > 0.30 and rho_sm > 0.85, f"rho_cell={rho_cell:.3f}, rho_sm={rho_sm:.3f}, sgn={sgn}"

    # Reversing both loop priors must flip growth_rate_ sign identically on both loops.
    np.testing.assert_allclose(g_by_ori[(1.0, -1.0)], -g_by_ori[(-1.0, 1.0)], atol=1e-10, rtol=1e-10)
