"""Regression tests for v0.7.0 geometry, committor, pseudotime/H1, and transport upgrades."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score

from rheon import Rheon
from rheon.transport import find_timecourse_roots_and_sinks


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def test_plateau_bandwidth_circle_density_and_1d_gaussian_nulls():
    """Plateau-interpolated local bandwidths keep the 5 test circles intact and abstain on 1D Gaussian nulls."""
    for nc in (400, 600, 900, 1200, 1800):
        rng = np.random.default_rng(12)
        th = rng.uniform(0.0, 2.0 * np.pi, nc)
        X = _embed(np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]), 25, rng, 0.04)
        m = Rheon(device="cpu", random_state=0).fit(X)
        assert m.n_cycles_ == 1 and len(m.components_) == 1, f"N={nc}: cyc={m.n_cycles_} nc={len(m.components_)}"

    # 1D isotropic and PCA-truncated Gaussian nulls abstain cleanly
    assert Rheon(device="cpu", random_state=0).fit(np.random.default_rng(10158).standard_normal((1500, 1))).abstained_
    rb = np.random.default_rng(10602).standard_normal((400, 11))
    rb -= rb.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(rb, full_matrices=False)
    assert Rheon(device="cpu", random_state=0).fit(rb @ Vt[:1].T).abstained_


def test_screened_feynman_kac_committors_balance_and_confidence():
    """Screened Feynman-Kac Robin committors stay balanced at root without collapsing tip confidence in high D."""
    rng = np.random.default_rng(42)
    s_tr, s_a, s_b = rng.uniform(0, 1, 500), rng.uniform(0, 1.5, 600), rng.uniform(0, 1.5, 600)
    Zy = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.06, 500), 0.2 * np.sin(2 * s_tr)]),
        np.column_stack([1 + s_a * 0.8, s_a * 0.7 + rng.normal(0, 0.06, 600), 0.2 * np.sin(2 + s_a)]),
        np.column_stack([1 + s_b * 0.8, -s_b * 0.7 + rng.normal(0, 0.06, 600), 0.2 * np.sin(2 + s_b)]),
    ])
    ty = np.concatenate([s_tr, 1 + s_a, 1 + s_b])
    arm = np.concatenate([np.zeros(500), np.ones(600), 2 * np.ones(600)])
    my = Rheon(device="cpu", random_state=0).fit(_embed(Zy, 50, rng, 0.04), root=int(np.argmin(ty)))
    assert my.n_terminals_ == 2
    assert float(my.fate_probs_[arm == 1].max(axis=1)[s_a > 1.0].mean()) > 0.90
    yt = (arm[arm > 0] == 1).astype(float)
    assert max(abs(float(pearsonr(yt, my.fate_probs_[arm > 0, k])[0])) for k in range(2)) > 0.88

    # Hierarchical 3-fate tree keeps 3 terminals, root balance (by Doob h-transform), and 1.0 switch-gene AUROC
    rh = np.random.default_rng(17)
    s0, sa, sbc, sb, sc = rh.uniform(0, 1, 400), rh.uniform(0, 1.5, 400), rh.uniform(0, 1, 350), rh.uniform(0, 1.5, 350), rh.uniform(0, 1.5, 350)
    Zh = np.vstack([
        np.column_stack([s0, rh.normal(0, 0.04, 400), rh.normal(0, 0.04, 400)]),
        np.column_stack([1 + sa * 0.8, sa * 0.7 + rh.normal(0, 0.04, 400), rh.normal(0, 0.04, 400)]),
        np.column_stack([1 + sbc * 0.8, -sbc * 0.7 + rh.normal(0, 0.04, 350), rh.normal(0, 0.04, 350)]),
        np.column_stack([1.8 + sb * 0.8, -0.7 + sb * 0.4 + rh.normal(0, 0.04, 350), sb * 0.6 + rh.normal(0, 0.04, 350)]),
        np.column_stack([1.8 + sc * 0.8, -0.7 - sc * 0.4 + rh.normal(0, 0.04, 350), -sc * 0.6 + rh.normal(0, 0.04, 350)]),
    ])
    th = np.concatenate([s0, 1 + sa, 1 + sbc, 2 + sb, 2 + sc])
    mh = Rheon(device="cpu", random_state=0).fit(_embed(Zh, 25, rh, 0.03), root=int(np.argmin(th)))
    assert mh.n_terminals_ == 3
    rf = mh.fate_probs_[int(np.argmin(th))]
    assert float(np.max(np.abs(rf - 1.0 / 3.0))) < 0.01
    expr = rh.normal(0, 1.0, (len(Zh), 80))
    for g in range(6):
        expr[1150:1500, g] += np.exp(-((sb - 0.4) / 0.35) ** 2) * 3.0
        expr[1500:, g] -= np.exp(-((sc - 0.4) / 0.35) ** 2) * 3.0
    yt_h = np.zeros(80, dtype=int); yt_h[:6] = 1
    dr = mh.driver_genes(expr)
    assert max(float(roc_auc_score(yt_h, np.abs(dr["scores"][:, k]))) for k in range(3)) > 0.99


def test_h1_core_hodge_orientation_and_velocity_diamond():
    """Core-restricted Hodge orients CW/CCW cycles and rejects velocity-supervised convergent diamonds."""
    rng = np.random.default_rng(12)
    th = rng.uniform(0.0, 2.0 * np.pi, 600)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    Xc = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)]) @ Q.T + rng.normal(0.0, 0.03, (600, 20))
    Vccw = np.column_stack([-np.sin(th), np.cos(th)]) @ Q.T
    for sgn in (+1.0, -1.0):
        mc = Rheon(device="cpu", random_state=0).fit(Xc, velocity_prior=sgn * Vccw)
        assert mc.n_cycles_ == 1
        assert float(np.mean(np.sum(mc.velocity_ * (sgn * Vccw), axis=1))) > 0.5

    r13 = np.random.default_rng(13)
    t1, t2 = r13.uniform(0.08, np.pi - 0.08, 450), r13.uniform(0.08, np.pi - 0.08, 450)
    Zd = np.vstack([
        np.column_stack([-np.cos(t1), np.sin(t1) + r13.normal(0, 0.04, 450)]),
        np.column_stack([-np.cos(t2), -np.sin(t2) + r13.normal(0, 0.04, 450)]),
    ])
    Vd = np.vstack([
        np.column_stack([np.sin(t1), np.cos(t1)]),
        np.column_stack([np.sin(t2), -np.cos(t2)]),
    ])
    Qd, _ = np.linalg.qr(r13.standard_normal((20, 2)))
    md = Rheon(device="cpu", random_state=0).fit(Zd @ Qd.T + r13.normal(0, 0.03, (900, 20)), velocity_prior=Vd @ Qd.T)
    assert md.n_cycles_ == 0
    assert float(spearmanr(np.concatenate([t1, t2]), md.pseudotime_)[0]) > 0.98


def test_sinkhorn_convergence_deg0_root_and_velocity_scale_invariance():
    """Active-support TI-Sinkhorn converges on long chains, degree-0 t0 roots persist, and velocity prior is scale-invariant."""
    D_iso = np.array([[0.0, 0.2, 10.0], [0.2, 0.0, 10.1], [10.0, 10.1, 0.0]])
    rts, snks = find_timecourse_roots_and_sinks(np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]]), D_iso, np.array([0.1, 0.1, 0.1]))
    assert rts == [2] and 2 not in snks

    rng = np.random.default_rng(99)
    s = rng.uniform(0.0, 1.0, 900)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X = np.column_stack([4.0 * s, 0.5 * np.sin(2.0 * np.pi * s)]) @ Q.T + rng.normal(0.0, 0.03, (900, 20))
    V = np.column_stack([np.full(900, 4.0), np.pi * np.cos(2.0 * np.pi * s)]) @ Q.T
    tl = np.floor(s * 12.0).clip(0, 11)

    mt = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl)
    assert mt.converged_["sinkhorn"] is True

    mv_lo = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl, velocity_prior=1e-3 * V)
    mv_hi = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl, velocity_prior=1e3 * V)
    mv_inv = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl, velocity_prior=-V)
    assert mv_lo.vel_prior_weight_ > 0.8 and mv_inv.vel_prior_weight_ == 0.0
    assert float(np.max(np.abs(mv_lo.pseudotime_ - mv_hi.pseudotime_))) < 1e-12
    assert float(np.max(np.abs(mv_lo.growth_rate_ - mv_hi.growth_rate_))) < 1e-11

    mvo_p = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
    mvo_m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=-V)
    mvo_hi = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=1e3 * V)
    assert float(spearmanr(s, mvo_p.pseudotime_)[0]) > 0.99
    assert float(spearmanr(s, mvo_m.pseudotime_)[0]) < -0.99
    assert float(np.max(np.abs(mvo_p.pseudotime_ - mvo_hi.pseudotime_))) < 1e-12
    assert mvo_p.converged_["stationary"] is True
    assert mvo_m.converged_["stationary"] is True


def test_null_time_labels_do_not_shadow_valid_velocity_prior():
    """Shuffled time_labels failing the BIC flux test must not override a valid velocity_prior."""
    rng = np.random.default_rng(71)
    s = rng.uniform(0.0, 1.0, 600)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X = np.column_stack([4.0 * s, 0.5 * np.sin(2.0 * np.pi * s)]) @ Q.T + rng.normal(0.0, 0.03, (600, 20))
    V = np.column_stack([np.full(600, 4.0), np.pi * np.cos(2.0 * np.pi * s)]) @ Q.T
    tl_null = rng.choice([0.0, 1.0, 2.0, 3.0], size=600)
    m = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl_null, velocity_prior=V)
    assert m.vel_prior_weight_ > 0.9
    assert float(spearmanr(s, m.pseudotime_)[0]) > 0.99
    assert m.converged_["stationary"] is True


def test_uot_slice_no_subnormal_clip_and_near_balanced_gamma():
    """TI-Sinkhorn stays accurate on extreme underflow entries and converges on asymmetric gamma=1e-14."""
    from scipy.special import logsumexp
    from rheon.transport import _solve_uot_slice

    K = np.array([[0.0, -900.0], [-900.0, 0.0]], dtype=np.float64)
    la = np.log(np.array([0.7, 0.3]))
    lb = np.log(np.array([0.4, 0.6]))
    u, v, conv = _solve_uot_slice(K, la, lb, lam_ub=0.9)
    assert conv is True
    assert float(np.max(np.abs(u - 0.9 * (la - logsumexp(K + v[None, :], axis=1))))) < 1e-8
    assert float(np.max(np.abs(v - 0.9 * (lb - logsumexp(K + u[:, None], axis=0))))) < 1e-8

    rng = np.random.default_rng(7)
    n = 25
    Ka = -rng.uniform(0.0, 2.0, (n, n))
    a = np.full(n, 0.01 / (n - 1)); a[0] = 0.99
    b = np.full(n, 1.0 / n)
    lam = 1.0 / (1.0 + 1e-14)
    ua, va, ca = _solve_uot_slice(Ka, np.log(a), np.log(b), lam_ub=lam)
    assert ca is True
    assert float(np.max(np.abs(ua - lam * (np.log(a) - logsumexp(Ka + va[None, :], axis=1))))) < 1e-9
