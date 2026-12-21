"""Regression tests for inverse truncated-MP rank recovery, Hartigan-Otsu bias, and sqrt-stabilized Morse peaks."""
from __future__ import annotations

import numpy as np

from rheon import Rheon
import rheon.geometry as geom


def test_marchenko_pastur_quantile_monotone_and_median():
    """Exact MP quantile inversion matches median and is strictly increasing across u in (0, 1)."""
    us = np.linspace(0.05, 0.95, 19)
    for beta in (1e-8, 0.01, 0.1, 0.5, 0.85, 1.0):
        qs = [geom.marchenko_pastur_quantile(beta, float(u)) for u in us]
        assert all(qs[i + 1] > qs[i] for i in range(len(qs) - 1))
        assert abs(geom.marchenko_pastur_quantile(beta, 0.5) - geom.marchenko_pastur_median_approx(beta)) < 1e-12


def test_truncated_mp_recovers_planted_spikes_and_rejects_nulls():
    """Top-50 PCA of N x 2000 matrices recovers exact planted spikes and avoids false spikes on nulls."""
    rng = np.random.default_rng(2026)
    for r_true in (0, 1, 3, 5):
        Xg = rng.standard_normal((150, 2000))
        if r_true > 0:
            U0, _ = np.linalg.qr(rng.standard_normal((150, r_true)))
            V0, _ = np.linalg.qr(rng.standard_normal((2000, r_true)))
            Xg += U0 @ np.diag(np.full(r_true, np.sqrt(2000.0) * 1.4)) @ V0.T
        Xg -= Xg.mean(axis=0, keepdims=True)
        U, sv, _ = np.linalg.svd(Xg, full_matrices=False)
        Xp = U[:, :50] * sv[:50]
        gd = geom.gavish_donoho_denoise(Xp, max_rows=150, seed=0, device="cpu")
        assert gd["r_mp"] == r_true, f"r_true={r_true}, got r_mp={gd['r_mp']}"

    # Untruncated small-N Gaussians stay free of static-null false positives
    for n_obs in (30, 60, 150, 300):
        for _ in range(10):
            Xn = rng.standard_normal((n_obs, 50))
            st = geom.test_component_static_null(Xn, {"M_c": min(n_obs, 50), "force_mp_static": False}, seed=0)
            assert st["is_static"] is True

    # Truncated N x 2000 -> PCA-50 Gaussians return r_mp == 0
    for n_obs in (60, 150, 300):
        for _ in range(5):
            Xg = rng.standard_normal((n_obs, 2000))
            Xg -= Xg.mean(axis=0, keepdims=True)
            U, sv, _ = np.linalg.svd(Xg, full_matrices=False)
            gd = geom.gavish_donoho_denoise(U[:, :50] * sv[:50], max_rows=n_obs, seed=0, device="cpu")
            assert gd["r_mp"] == 0


def test_truncated_mp_invariances_and_zero_column_padding():
    """Truncated-MP denoising is strictly invariant to zero-padding, scale/shift, rotation, and permutation."""
    rng = np.random.default_rng(77)
    Xg = rng.standard_normal((160, 1500))
    U0, _ = np.linalg.qr(rng.standard_normal((160, 3)))
    V0, _ = np.linalg.qr(rng.standard_normal((1500, 3)))
    Xg += U0 @ np.diag([np.sqrt(1500.0) * 2.0, np.sqrt(1500.0) * 1.6, np.sqrt(1500.0) * 1.4]) @ V0.T
    Xg -= Xg.mean(axis=0, keepdims=True)
    U, sv, _ = np.linalg.svd(Xg, full_matrices=False)
    Xp = U[:, :50] * sv[:50]

    gd0 = geom.gavish_donoho_denoise(Xp, max_rows=160, seed=0, device="cpu")
    assert gd0["r_mp"] == 3

    gdp = geom.gavish_donoho_denoise(np.hstack([Xp, np.zeros((160, 100))]), max_rows=160, seed=0, device="cpu")
    assert gdp["r_mp"] == 3 and float(np.max(np.abs(gd0["X_den"] - gdp["X_den"]))) < 1e-12

    gds = geom.gavish_donoho_denoise(Xp * 1e-3 + rng.normal(50.0, 20.0, (1, 50)), max_rows=160, seed=0, device="cpu")
    assert gds["r_mp"] == 3 and float(np.max(np.abs(gd0["X_den"] - gds["X_den"]))) < 1e-10

    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)))
    gdr = geom.gavish_donoho_denoise(Xp @ Q, max_rows=160, seed=0, device="cpu")
    assert gdr["r_mp"] == 3 and float(np.max(np.abs(gd0["X_den"] - gdr["X_den"]))) < 1e-12

    perm = rng.permutation(160)
    iperm = np.argsort(perm)
    gdq = geom.gavish_donoho_denoise(Xp[perm], max_rows=160, seed=0, device="cpu")
    assert gdq["r_mp"] == 3 and float(np.max(np.abs(gd0["X_den"] - gdq["X_den"][iperm]))) < 1e-12


def test_hartigan_otsu_finite_sample_unbiasedness():
    """Exact 1 - 2/pi - 1/n corrects small-sample downward bias of weighted 1-D Otsu within-variance."""
    rng = np.random.default_rng(19)
    gw = 1.0 - 2.0 / np.pi
    for n in (15, 30, 60):
        w = np.full(n, 1.0 / float(n))
        vals = []
        for _ in range(1000):
            t = rng.standard_normal(n)
            t -= float(np.mean(t))
            vt = float(np.dot(t, t)) / float(n)
            vals.append(geom._otsu_within_variance(t, w, vt) / vt)
        assert abs(float(np.mean(vals)) - (gw - 1.0 / float(n))) < 0.01


def test_sqrt_morse_keeps_linear_single_terminal():
    """Euclidean diffusion-map norm sqrt(h_refl) preserves single-terminal output on a clean linear trajectory."""
    rng = np.random.default_rng(314)
    s = rng.uniform(0.0, 1.0, 800)
    Z = np.column_stack([4.0 * s, 0.3 * np.sin(np.pi * s)])
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.04, (800, 20))
    m = Rheon(device="cpu", random_state=0).fit(X, root=int(np.argmin(s)))
    assert not m.abstained_ and m.n_terminals_ == 1
