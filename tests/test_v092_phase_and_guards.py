"""Regression tests for Rheon v0.9.2 Track E: canonical cyclic_phase_ sign alignment and zero-diameter static guard."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.topology import _canonical_metric_node_rank, weighted_rips_h1


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))


def _signed_phase_error(th_a: np.ndarray, th_b: np.ndarray) -> tuple[int, float, float]:
    """Return (sign in {+1, -1}, max_offset_err, max_raw_err) over jointly finite cells."""
    mask = np.isfinite(th_a) & np.isfinite(th_b)
    assert int(np.sum(mask)) > 0, "Expected finite cyclic_phase_ entries"
    a, b = th_a[mask], th_b[mask]
    raw_pos = float(np.max(np.abs(np.angle(np.exp(1j * (a - b))))))
    off_pos = float(np.angle(np.mean(np.exp(1j * (a - b)))))
    err_pos = float(np.max(np.abs(np.angle(np.exp(1j * ((a - b) - off_pos))))))
    off_neg = float(np.angle(np.mean(np.exp(1j * (a + b)))))
    err_neg = float(np.max(np.abs(np.angle(np.exp(1j * ((a + b) - off_neg))))))
    sgn = 1 if err_pos <= err_neg else -1
    return sgn, err_pos, raw_pos


def test_cyclic_phase_canonical_sign_and_offset_invariance():
    """Unoriented cyclic_phase_ keeps exact sign (+1) and offset across 8 permutations, 5 rotations, -X, scale, and shift."""
    rng = np.random.default_rng(2026)

    # 1. Pure eccentric cycle in R^20
    th_c = rng.uniform(0.0, 2.0 * np.pi, 420)
    X_cyc = _embed(np.column_stack([2.2 * np.cos(th_c), 1.3 * np.sin(th_c)]), 20, rng, noise=0.05)

    # 2. Cycle with exiting branch (looping / cycle_to_branch) in R^20
    th_l = rng.uniform(0.0, 2.0 * np.pi, 360)
    s_b = rng.uniform(0.0, 2.8, 180)
    Z_loop = np.vstack([
        np.column_stack([1.8 * np.cos(th_l), 1.4 * np.sin(th_l)]),
        np.column_stack([1.8 + s_b, 0.15 * np.sin(2.0 * s_b)]),
    ])
    X_loop = _embed(Z_loop, 20, rng, noise=0.05)

    for label, X in [("pure_cycle", X_cyc), ("cycle_to_branch", X_loop)]:
        m0 = Rheon(device="cpu", random_state=0).fit(X)
        assert m0.n_cycles_ >= 1, f"{label}: expected >= 1 cycle"

        # 8 random row permutations: 0/8 sign reversals + tight raw & offset phase parity
        for s in range(8):
            perm = np.random.default_rng(100 + s).permutation(len(X))
            mp = Rheon(device="cpu", random_state=0).fit(X[perm])
            assert mp.n_cycles_ == m0.n_cycles_
            sgn, err_pos, raw_pos = _signed_phase_error(m0.cyclic_phase_[perm], mp.cyclic_phase_)
            assert sgn == 1, f"{label} perm {s}: flipped sign!"
            assert err_pos < 1e-10, f"{label} perm {s}: err_pos={err_pos}"
            assert raw_pos < 1e-10, f"{label} perm {s}: raw_pos={raw_pos}"
            assert float(np.max(np.abs(m0.velocity_[perm] - mp.velocity_))) < 1e-9

        # 5 random orthogonal rotations X @ Q: 0/5 sign reversals
        for s in range(5):
            Q, _ = np.linalg.qr(np.random.default_rng(200 + s).standard_normal((X.shape[1], X.shape[1])))
            mq = Rheon(device="cpu", random_state=0).fit(X @ Q)
            assert mq.n_cycles_ == m0.n_cycles_
            sgn, err_pos, raw_pos = _signed_phase_error(m0.cyclic_phase_, mq.cyclic_phase_)
            assert sgn == 1, f"{label} rot {s}: flipped sign!"
            assert err_pos < 1e-10, f"{label} rot {s}: err_pos={err_pos}"
            assert raw_pos < 1e-10, f"{label} rot {s}: raw_pos={raw_pos}"

        # Exact negation -X, scale 1e-4, and shift +500
        for tag, X_tf in [
            ("neg", -X),
            ("scale", X * 1e-4),
            ("shift", X + 500.0),
        ]:
            mt = Rheon(device="cpu", random_state=0).fit(X_tf)
            assert mt.n_cycles_ == m0.n_cycles_
            sgn, err_pos, raw_pos = _signed_phase_error(m0.cyclic_phase_, mt.cyclic_phase_)
            assert sgn == 1, f"{label} {tag}: flipped sign!"
            assert err_pos < 1e-8, f"{label} {tag}: err_pos={err_pos}"
            assert raw_pos < 1e-8, f"{label} {tag}: raw_pos={raw_pos}"


def test_weighted_rips_h1_fallback_and_large_mc_sign_invariance():
    """Direct weighted_rips_h1 canonical sign invariance on both motion_edge_mask=None and M_c > 300 paths."""
    rng = np.random.default_rng(314)
    M_c = 340
    th = rng.uniform(0.0, 2.0 * np.pi, M_c)
    Z = np.column_stack([2.0 * np.cos(th), 1.5 * np.sin(th)]) + rng.normal(0.0, 0.04, (M_c, 2))
    D = cdist(Z, Z, metric="euclidean")
    eps = np.full(M_c, 0.05, dtype=np.float64)

    h0 = weighted_rips_h1(Z, D, eps, 1.0, seed=0, n_null_draws=19, X_c=Z, sigma_noise=0.04)
    assert h0["n_cycles"] >= 1
    perm = rng.permutation(M_c)
    Q, _ = np.linalg.qr(rng.standard_normal((2, 2)))
    Zp = (Z @ Q)[perm]
    Dp = cdist(Zp, Zp, metric="euclidean")
    hp = weighted_rips_h1(Zp, Dp, eps, 1.0, seed=0, n_null_draws=19, X_c=Zp, sigma_noise=0.04)
    assert hp["n_cycles"] >= 1
    sgn, err_pos, raw_pos = _signed_phase_error(h0["theta"][perm], hp["theta"])
    assert sgn == 1 and err_pos < 1e-10 and raw_pos < 1e-10

    # Metric rank tie-breaking on an exact symmetric regular polygon (all r2 identical)
    ang = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    Z_poly = np.column_stack([np.cos(ang), np.sin(ang)])
    D_poly = cdist(Z_poly, Z_poly, metric="euclidean")
    rk = _canonical_metric_node_rank(D_poly)
    assert sorted(rk.tolist()) == list(range(12))


def test_zero_diameter_component_static_guard():
    """Zero-diameter components unconditionally abstain (NaN pseudotime_, 0.0 root_distance_ if rooted, no active NaN)."""
    rng = np.random.default_rng(42)

    # 1. Pure constant array: unrooted, rooted (int and mask), time_labels, velocity_prior, and transform()
    X_const = np.full((80, 10), 3.14, dtype=np.float64)
    m_cu = Rheon(device="cpu", random_state=0).fit(X_const)
    assert m_cu.abstained_ is True
    assert m_cu.orientation_identifiable_ is False
    assert bool(np.all(m_cu.is_static_))
    assert bool(np.all(np.isnan(m_cu.pseudotime_)))
    assert m_cu.components_[0]["static_reason"] == "zero_diameter"

    with pytest.warns(UserWarning, match="root_distance_"):
        m_cr = Rheon(device="cpu", random_state=0).fit(X_const, root=0)
    assert m_cr.abstained_ is True
    assert m_cr.orientation_identifiable_ is False
    assert bool(np.all(m_cr.is_static_))
    assert bool(np.all(np.isnan(m_cr.pseudotime_)))
    assert m_cr.root_distance_ is not None
    assert bool(np.all(m_cr.root_distance_ == 0.0))
    tr_c = m_cr.transform(np.full((12, 10), 3.14, dtype=np.float64))
    assert bool(np.all(tr_c["is_static"]))
    assert bool(np.all(np.isnan(tr_c["pseudotime"])))
    assert bool(np.all(tr_c["root_distance"] == 0.0))

    m_ct = Rheon(device="cpu", random_state=0).fit(
        X_const, time_labels=np.linspace(0.0, 1.0, 80), velocity_prior=np.ones((80, 10)),
    )
    assert m_ct.abstained_ is True and m_ct.orientation_identifiable_ is False
    assert bool(np.all(np.isnan(m_ct.pseudotime_)))

    # 2. 2-point degenerate arrays (small and >256 RPCholesky path)
    for n_half in (2, 5, 200):
        X_2pt = np.vstack([np.zeros((n_half, 8)), np.full((n_half, 8), 5.0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m2 = Rheon(device="cpu", random_state=0).fit(X_2pt)
            m2r = Rheon(device="cpu", random_state=0).fit(X_2pt, root=0)
        for mod in (m2, m2r):
            assert mod.abstained_ is True
            assert mod.orientation_identifiable_ is False
            act = ~mod.is_static_
            assert not np.any(act)
            assert bool(np.all(np.isnan(mod.pseudotime_)))

    # 3. Multi-component mixture: 1 real 1D trajectory + 1 constant zero-diameter blob
    s = np.linspace(0.0, 1.0, 300)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    X_traj = np.column_stack([4.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (300, 12))
    X_blob = np.full((80, 12), 20.0, dtype=np.float64)
    X_mix = np.vstack([X_traj, X_blob])

    # Unrooted mixture
    m_mu = Rheon(device="cpu", random_state=0).fit(X_mix)
    assert m_mu.abstained_ is False
    assert len(m_mu.components_) == 2
    assert bool(np.all(~m_mu.is_static_[:300]))
    assert bool(np.all(m_mu.is_static_[300:]))
    assert bool(np.all(np.isfinite(m_mu.pseudotime_[~m_mu.is_static_])))
    assert bool(np.all(np.isnan(m_mu.pseudotime_[m_mu.is_static_])))
    assert abs(float(spearmanr(s, m_mu.pseudotime_[:300])[0])) > 0.97
    assert any(c.get("static_reason") == "zero_diameter" for c in m_mu.components_)

    # Rooted inside the constant blob: blob must get root_distance_ == 0.0 (zero NaNs!), not NaN
    with pytest.warns(UserWarning, match="root_distance_"):
        m_mb = Rheon(device="cpu", random_state=0).fit(X_mix, root=300)
    assert m_mb.abstained_ is False
    assert m_mb.orientation_identifiable_ is False
    assert bool(np.all(m_mb.is_static_[300:]))
    assert bool(np.all(np.isnan(m_mb.pseudotime_[300:])))
    assert bool(np.all(np.isfinite(m_mb.pseudotime_[~m_mb.is_static_])))
    assert m_mb.root_distance_ is not None
    assert bool(np.all(m_mb.root_distance_[300:] == 0.0))

    # Rooted with boolean mask covering both trajectory root and constant blob
    rmask = np.zeros(380, dtype=bool)
    rmask[[0, 300]] = True
    with pytest.warns(UserWarning, match="root_distance_"):
        m_mm = Rheon(device="cpu", random_state=0).fit(X_mix, root=rmask)
    assert m_mm.orientation_identifiable_ is True
    assert bool(np.all(np.isfinite(m_mm.pseudotime_[~m_mm.is_static_])))
    assert bool(np.all(np.isnan(m_mm.pseudotime_[m_mm.is_static_])))
    assert bool(np.all(m_mm.root_distance_[300:] == 0.0))
    assert float(spearmanr(s, m_mm.pseudotime_[:300])[0]) > 0.97

    # transform() parity on mixed trajectory + constant blob
    tr_m = m_mm.transform(np.vstack([X_traj[:10], X_blob[:10]]))
    assert bool(np.all(~tr_m["is_static"][:10])) and bool(np.all(np.isfinite(tr_m["pseudotime"][:10])))
    assert bool(np.all(tr_m["is_static"][10:])) and bool(np.all(np.isnan(tr_m["pseudotime"][10:])))
    assert bool(np.all(tr_m["root_distance"][10:] == 0.0))

    # 4. Zero-diameter component in Z_c with strictly orthogonal 2-D structure in discarded noise dims
    X_t2 = np.zeros((300, 12))
    X_t2[:, 0] = 4.0 * s
    X_t2[:, 1] = 0.8 * np.sin(np.pi * s)
    X_t2[:, :2] += rng.normal(0.0, 0.04, (300, 2))
    X_t2[:, 2:10] = rng.normal(0.0, 0.08, (300, 8))
    th_orth = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    X_b2 = np.zeros((80, 12))
    X_b2[:, 0] = 20.0
    X_b2[:, 10] = 0.015 * np.cos(th_orth)
    X_b2[:, 11] = 0.015 * np.sin(th_orth)
    m_orth = Rheon(device="cpu", random_state=0).fit(np.vstack([X_t2, X_b2]))
    assert bool(np.all(np.isfinite(m_orth.pseudotime_[~m_orth.is_static_])))
    assert bool(np.all(m_orth.is_static_[300:]))
    assert any(c.get("static_reason") == "zero_diameter" for c in m_orth.components_)
