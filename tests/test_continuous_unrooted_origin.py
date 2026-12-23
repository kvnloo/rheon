"""Regression tests for switch-free continuous Rayleigh diffusion-tensor unrooted origin."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.tpt import diffusion_tensor_origin, rayleigh_diffusion_origin


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.03) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def _abs_sp(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return abs(float(spearmanr(a[m], b[m])[0]))


def test_unrooted_origin_recovers_trunks_and_star_hubs():
    """Single continuous functional selects trunk tips on Y/tree graphs and hubs on stars."""
    # Symmetric Y (5 seeds): selects trunk tip instead of interior fork
    y_rhos = []
    for sd in range(5):
        rg = np.random.default_rng(2026 + sd)
        s0, s1, s2 = rg.uniform(0, 1, 400), rg.uniform(0, 1, 400), rg.uniform(0, 1, 400)
        Z = np.vstack([
            np.column_stack([s0, rg.normal(0, 0.04, 400)]),
            np.column_stack([1.0 + s1 * np.cos(0.7), s1 * np.sin(0.7) + rg.normal(0, 0.04, 400)]),
            np.column_stack([1.0 + s2 * np.cos(-0.7), s2 * np.sin(-0.7) + rg.normal(0, 0.04, 400)]),
        ])
        t = np.concatenate([s0, 1.0 + s1, 1.0 + s2])
        m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 20, rg, 0.04))
        assert not m.abstained_
        assert m.components_[0]["orientation_identifiable"] is False
        y_rhos.append(_abs_sp(t, m.pseudotime_))
    assert float(np.mean(y_rhos)) >= 0.98 and min(y_rhos) >= 0.95, f"sym_y={y_rhos}"

    # Short-trunk Y
    rg = np.random.default_rng(3031)
    s0, s1, s2 = rg.uniform(0, 0.4, 200), rg.uniform(0, 1.0, 450), rg.uniform(0, 1.0, 450)
    Z_sh = np.vstack([
        np.column_stack([s0, rg.normal(0, 0.03, 200)]),
        np.column_stack([0.4 + s1 * np.cos(0.7), s1 * np.sin(0.7) + rg.normal(0, 0.03, 450)]),
        np.column_stack([0.4 + s2 * np.cos(-0.7), s2 * np.sin(-0.7) + rg.normal(0, 0.03, 450)]),
    ])
    t_sh = np.concatenate([s0, 0.4 + s1, 0.4 + s2])
    m_sh = Rheon(device="cpu", random_state=0).fit(_embed(Z_sh, 20, rg, 0.03))
    assert _abs_sp(t_sh, m_sh.pseudotime_) >= 0.95

    # Symmetric 5-arm star: preserves center hub
    rg = np.random.default_rng(4041)
    arms = [
        np.column_stack([rk * np.cos(2.0 * np.pi * k / 5.0), rk * np.sin(2.0 * np.pi * k / 5.0)])
        for k in range(5) for rk in [rg.uniform(0.0, 1.0, 250)]
    ]
    Z_st = np.vstack(arms)
    t_st = np.linalg.norm(Z_st, axis=1)
    m_st = Rheon(device="cpu", random_state=0).fit(_embed(Z_st, 15, rg, 0.03))
    assert _abs_sp(t_st, m_st.pseudotime_) >= 0.97

    # Uneven 5-arm star: stays centered near hub/short-arm under deterministic v0.8.1 landmarks
    # (5-seed mean 0.867, min 0.855 vs stochastic RPCholesky 0.912)
    us_rhos = []
    for sd in range(5):
        rg = np.random.default_rng(5050 + sd)
        lens = [1.0, 0.8, 0.6, 0.4, 0.3]
        arms = [
            np.column_stack([rk * np.cos(2.0 * np.pi * k / 5.0), rk * np.sin(2.0 * np.pi * k / 5.0)])
            for k, L in enumerate(lens) for rk in [rg.uniform(0.0, L, int(300 * L))]
        ]
        Z_u = np.vstack(arms)
        t_u = np.linalg.norm(Z_u, axis=1)
        m_u = Rheon(device="cpu", random_state=0).fit(_embed(Z_u, 15, rg, 0.03))
        us_rhos.append(_abs_sp(t_u, m_u.pseudotime_))
    assert float(np.mean(us_rhos)) >= 0.85 and min(us_rhos) >= 0.83, f"uneven_star5={us_rhos}"

    # 3-D binary tree (acyclic): selects trunk tip
    rg = np.random.default_rng(6061)
    s0, sa, sb = rg.uniform(0, 0.8, 250), rg.uniform(0, 0.8, 250), rg.uniform(0, 0.8, 250)
    s1, s2, s3, s4 = [rg.uniform(0, 0.8, 250) for _ in range(4)]
    Z_bt = np.vstack([
        np.column_stack([s0, rg.normal(0, 0.025, 250), rg.normal(0, 0.025, 250)]),
        np.column_stack([0.8 + sa * 0.8, sa * 0.6 + rg.normal(0, 0.025, 250), rg.normal(0, 0.025, 250)]),
        np.column_stack([0.8 + sb * 0.8, -sb * 0.6 + rg.normal(0, 0.025, 250), rg.normal(0, 0.025, 250)]),
        np.column_stack([1.44 + s1 * 0.8, 0.48 + s1 * 0.3 + rg.normal(0, 0.025, 250), s1 * 0.5 + rg.normal(0, 0.025, 250)]),
        np.column_stack([1.44 + s2 * 0.8, 0.48 + s2 * 0.3 + rg.normal(0, 0.025, 250), -s2 * 0.5 + rg.normal(0, 0.025, 250)]),
        np.column_stack([1.44 + s3 * 0.8, -0.48 - s3 * 0.3 + rg.normal(0, 0.025, 250), s3 * 0.5 + rg.normal(0, 0.025, 250)]),
        np.column_stack([1.44 + s4 * 0.8, -0.48 - s4 * 0.3 + rg.normal(0, 0.025, 250), -s4 * 0.5 + rg.normal(0, 0.025, 250)]),
    ])
    t_bt = np.concatenate([s0, 0.8 + sa, 0.8 + sb, 1.6 + s1, 1.6 + s2, 1.6 + s3, 1.6 + s4])
    m_bt = Rheon(device="cpu", random_state=0).fit(_embed(Z_bt, 20, rg, 0.025))
    assert _abs_sp(t_bt, m_bt.pseudotime_) >= 0.90

    # 1-D curved arc: selects an endpoint rather than midpoint
    rg = np.random.default_rng(7071)
    s = rg.uniform(0.0, 1.0, 800)
    Z_arc = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)])
    m_arc = Rheon(device="cpu", random_state=0).fit(_embed(Z_arc, 15, rg, 0.04))
    assert _abs_sp(s, m_arc.pseudotime_) >= 0.99


def test_unrooted_origin_symmetries_and_transform_parity():
    """Unrooted origin and pseudotime are invariant to permutation, rotation, scale, and shift."""
    rg = np.random.default_rng(8081)
    s0, s1, s2 = rg.uniform(0, 1, 300), rg.uniform(0, 1, 300), rg.uniform(0, 1, 300)
    Z = np.vstack([
        np.column_stack([s0, rg.normal(0, 0.04, 300)]),
        np.column_stack([1.0 + s1 * np.cos(0.7), s1 * np.sin(0.7) + rg.normal(0, 0.04, 300)]),
        np.column_stack([1.0 + s2 * np.cos(-0.7), s2 * np.sin(-0.7) + rg.normal(0, 0.04, 300)]),
    ])
    X = _embed(Z, 16, rg, 0.04)
    perm = rg.permutation(len(X))
    Q, _ = np.linalg.qr(rg.standard_normal((16, 16)))

    m0 = Rheon(device="cpu", random_state=0).fit(X)
    mp = Rheon(device="cpu", random_state=0).fit(X[perm])
    mr = Rheon(device="cpu", random_state=0).fit(X @ Q)
    ms = Rheon(device="cpu", random_state=0).fit(X * 1e-4 + 250.0)

    assert float(np.max(np.abs(m0.pseudotime_[perm] - mp.pseudotime_))) < 1e-9
    assert float(np.max(np.abs(m0.pseudotime_ - mr.pseudotime_))) < 1e-9
    assert float(np.max(np.abs(m0.pseudotime_ - ms.pseudotime_))) < 1e-7
    tr = m0.transform(X[:100])
    assert float(np.max(np.abs(m0.pseudotime_[:100] - tr["pseudotime"]))) == 0.0


def test_rayleigh_diffusion_origin_direct_invariances_and_edge_cases():
    """Direct unit checks: extreme scaling, permutation, rotation, degenerate inputs, and large r."""
    from scipy.spatial.distance import cdist
    from scipy.sparse.csgraph import shortest_path

    # 1. Exact Y graph with extreme scale factors 1e-10 and 1e+10
    pts = np.vstack([
        np.column_stack([np.linspace(0.0, 0.9, 6), np.zeros(6)]),
        np.array([[1.0, 0.0]]),
        np.column_stack([1.0 + np.linspace(0.15, 1.0, 6) * np.cos(0.7), np.linspace(0.15, 1.0, 6) * np.sin(0.7)]),
        np.column_stack([1.0 + np.linspace(0.15, 1.0, 6) * np.cos(-0.7), np.linspace(0.15, 1.0, 6) * np.sin(-0.7)]),
    ])
    Mc = len(pts)
    D = cdist(pts, pts)
    em = (D > 0) & (D <= 0.25)
    el = np.where(em, D, 0.0)
    D_geo = shortest_path(el, directed=False)
    K = np.exp(-(D ** 2) / (4.0 * 0.04))
    P1 = K / K.sum(axis=1, keepdims=True)
    pi = K.sum(axis=1) / K.sum()

    idx0, sc0 = rayleigh_diffusion_origin(P1, pi, pts, D, D_geo, em, el)
    assert idx0 == 0  # trunk tip

    for c in (1e-10, 1e10):
        idx_c, sc_c = rayleigh_diffusion_origin(P1, pi, pts * c + 5.0 * c, D * c, D_geo * c, em, el * c)
        assert idx_c == idx0
        assert float(np.max(np.abs(sc_c - sc0))) < 1e-10

    rg = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rg.standard_normal((2, 2)))
    idx_r, sc_r = rayleigh_diffusion_origin(P1, pi, pts @ Q, D, D_geo, em, el)
    assert idx_r == idx0 and float(np.max(np.abs(sc_r - sc0))) < 1e-12

    perm = rg.permutation(Mc)
    idx_p, sc_p = rayleigh_diffusion_origin(
        P1[np.ix_(perm, perm)], pi[perm], pts[perm], D[np.ix_(perm, perm)],
        D_geo[np.ix_(perm, perm)], em[np.ix_(perm, perm)], el[np.ix_(perm, perm)],
    )
    assert perm[idx_p] == idx0 and float(np.max(np.abs(sc_p - sc0[perm]))) < 1e-12

    # 2. Backward compatibility of diffusion_tensor_origin
    dt_i, dt_s = diffusion_tensor_origin(P1, pts)
    assert dt_s.shape == (Mc,) and np.all(np.isfinite(dt_s)) and 0 <= dt_i < Mc

    # 3. Degenerate cases: Mc=1, Mc=2, r=1, no edges, identical coords, zero pi, inf D_geo
    assert rayleigh_diffusion_origin(np.ones((1, 1)), np.ones(1), np.zeros((1, 2)), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1), bool), np.zeros((1, 1)))[0] == 0
    Z1 = np.linspace(0.0, 1.0, 8)[:, None]
    D1 = cdist(Z1, Z1)
    em1 = (D1 > 0) & (D1 <= 0.2)
    P_1 = np.exp(-D1 ** 2 / 0.05); P_1 /= P_1.sum(axis=1, keepdims=True)
    i1, s1 = rayleigh_diffusion_origin(P_1, np.zeros(8), Z1, D1, shortest_path(np.where(em1, D1, 0.0), directed=False), em1, np.where(em1, D1, 0.0))
    assert i1 in (0, 7) and np.all(np.isfinite(s1))

    i_ne, s_ne = rayleigh_diffusion_origin(P1, pi, pts, D, D_geo, np.zeros_like(em), np.zeros_like(el))
    assert 0 <= i_ne < Mc and np.all(np.isfinite(s_ne))

    i_z, s_z = rayleigh_diffusion_origin(P1, pi, np.zeros_like(pts), np.zeros_like(D), np.zeros_like(D_geo), em, np.zeros_like(el))
    assert i_z == 0 and np.all(np.isfinite(s_z))

    D_inf = D_geo.copy(); D_inf[0, -1] = D_inf[-1, 0] = np.inf
    i_inf, s_inf = rayleigh_diffusion_origin(P1, pi, pts, D, D_inf, em, el)
    assert 0 <= i_inf < Mc and np.all(np.isfinite(s_inf))

    # 4. Large r > 32 (exercises non-ZZ_flat covariance path and chunked tile sizing)
    pts_hi = np.hstack([pts, np.zeros((Mc, 38))])
    i_hi, s_hi = rayleigh_diffusion_origin(P1, pi, pts_hi, D, D_geo, em, el)
    assert i_hi == idx0 and float(np.max(np.abs(s_hi - sc0))) < 1e-11


def test_supervised_and_cycle_paths_do_not_call_unrooted_origin(monkeypatch):
    """Rooted, timecourse, potency, velocity, and cycle paths never invoke rayleigh_diffusion_origin."""
    import rheon.model as rmod

    def _boom(*args, **kwargs):
        raise AssertionError("rayleigh_diffusion_origin must not be called on supervised/cycle paths")

    monkeypatch.setattr(rmod, "rayleigh_diffusion_origin", _boom)

    rg = np.random.default_rng(9091)
    s = rg.uniform(0.0, 1.0, 900)
    Q, _ = np.linalg.qr(rg.standard_normal((12, 2)))
    X = np.column_stack([2.5 * s, 0.5 * np.sin(np.pi * s)]) @ Q.T + rg.normal(0.0, 0.06, (900, 12))
    V = np.column_stack([np.full(900, 2.5), 0.5 * np.pi * np.cos(np.pi * s)]) @ Q.T
    tl = np.floor(s * 4.0).clip(0, 3)
    pot = 1.0 - s
    cts = rg.poisson(5.0, size=(900, 40)).astype(np.float64)

    mr = Rheon(device="cpu", random_state=0).fit(X, root=int(np.argmin(s)))
    assert len(mr.components_) == 1
    Rheon(device="cpu", random_state=0).fit(X, time_labels=tl)
    Rheon(device="cpu", random_state=0).fit(X, potency_prior=pot)
    Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
    Rheon(device="cpu", random_state=0).fit(X, counts=cts, potency_prior=pot)

    th = rg.uniform(0.0, 2.0 * np.pi, 600)
    Xc = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]) @ Q.T + rg.normal(0.0, 0.03, (600, 12))
    mc = Rheon(device="cpu", random_state=0).fit(Xc)
    assert mc.n_cycles_ == 1
