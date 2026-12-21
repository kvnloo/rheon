"""Regression tests for Rheon v0.9.0-r5: (N, 0) empty latent handling, sigma_entry2, first-peak bandwidth, and Varadhan potential."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.geometry import gavish_donoho_denoise, local_berry_harlim_bandwidths


def test_empty_zero_column_latent_unrooted_rooted_and_transform():
    """Empty (N, 0) latent matrices emit UserWarning, abstain cleanly, and support transform((M, 0))."""
    for X_empty in (np.empty((50, 0), dtype=np.float32), sp.csr_matrix((50, 0), dtype=np.float64)):
        # Unrooted
        with pytest.warns(UserWarning, match="zero-column"):
            mu = Rheon(device="cpu", random_state=0).fit(X_empty)
        assert mu.is_fitted_ is True
        assert mu.abstained_ is True
        assert mu.is_static_.shape == (50,) and bool(np.all(mu.is_static_))
        assert mu.n_cycles_ == 0 and mu.n_roots_ == 0 and mu.n_terminals_ == 0 and mu.n_fates_ == 0
        assert mu.pseudotime_.shape == (50,) and bool(np.all(np.isnan(mu.pseudotime_)))
        assert mu.fate_probs_.shape == (50, 0)
        assert mu.velocity_.shape == (50, 0)
        s = mu.summary()
        assert s["abstained"] is True and s["n_cells"] == 50 and s["n_cycles"] == 0

        # Rooted (scalar int)
        with pytest.warns(UserWarning, match="zero-column"):
            mr = Rheon(device="cpu", random_state=0).fit(X_empty, root=0)
        assert mr.abstained_ is True and bool(np.all(mr.is_static_))
        assert mr.n_cycles_ == 0 and mr.n_roots_ == 0 and mr.n_terminals_ == 0
        assert bool(np.all(np.isnan(mr.pseudotime_)))

        # Rooted (boolean mask) + zero-column velocity_prior
        rmask = np.zeros(50, dtype=bool)
        rmask[3] = True
        with pytest.warns(UserWarning, match="zero-column"):
            mm = Rheon(device="cpu", random_state=0).fit(X_empty, root=rmask, velocity_prior=np.empty((50, 0)))
        assert mm.abstained_ is True and bool(np.all(np.isnan(mm.pseudotime_)))

        # transform() on (M, 0) dense & sparse
        for X_new in (np.empty((12, 0), dtype=np.float64), sp.csr_matrix((12, 0), dtype=np.float32)):
            tr = mr.transform(X_new)
            assert tr["pseudotime"].shape == (12,) and bool(np.all(np.isnan(tr["pseudotime"])))
            assert tr["is_static"].shape == (12,) and bool(np.all(tr["is_static"]))
            assert tr["fate_probs"].shape == (12, 0)
            assert tr["velocity"].shape == (12, 0)
            assert tr["p_id"].shape == (12,) and bool(np.all(np.isfinite(tr["p_id"])))
            assert float(np.min(tr["p_id"])) >= 0.0 and float(np.max(tr["p_id"])) <= 1.0

        # Wrong feature count on transform() still raises ValueError
        with pytest.raises(ValueError):
            mr.transform(np.zeros((5, 3), dtype=np.float32))

    # Too few rows still raises ValueError even when D == 0
    with pytest.raises(ValueError):
        Rheon(device="cpu", random_state=0).fit(np.empty((2, 0), dtype=np.float32))

    # Wrong velocity_prior column count still raises ValueError
    with pytest.raises(ValueError):
        Rheon(device="cpu", random_state=0).fit(np.empty((20, 0)), velocity_prior=np.zeros((20, 2)))


def test_truncated_mp_entrywise_noise_variance_matches_ambient_scale():
    """On top-50 PCs of a wide spiked matrix, sigma_entry2 recovers true entrywise noise (strictly <= sigma_mp2)."""
    rng = np.random.default_rng(1234)
    m, G = 400, 800
    u = rng.uniform(0.0, 1.0, m)
    v = rng.standard_normal(G); v /= np.linalg.norm(v)
    X_full = 40.0 * np.outer(u - u.mean(), v) + rng.standard_normal((m, G))
    Xc = X_full - X_full.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pc50 = U[:, :50] * s[:50]

    gd = gavish_donoho_denoise(X_pc50, seed=0, device="cpu")
    true_var_norm = 1.0 / (gd["rms_scale"] ** 2)
    assert gd["sigma_entry2"] < gd["sigma_mp2"]
    # sigma_entry2 should be within a factor of 2 of the true entrywise variance (whereas sigma_mp2 is inflated >3x)
    assert 0.4 * true_var_norm <= gd["sigma_entry2"] <= 2.5 * true_var_norm

    # Untruncated matrix: sigma_entry2 equals sigma_mp2 (no deflation beyond MP bulk)
    X_un = 25.0 * np.outer(u - u.mean(), rng.standard_normal(40) / np.sqrt(40)) + rng.standard_normal((m, 40))
    gd_u = gavish_donoho_denoise(X_un, seed=0, device="cpu")
    assert gd_u["sigma_entry2"] <= gd_u["sigma_mp2"] + 1e-12


def test_first_peak_bandwidth_avoids_cross_branch_void_jump():
    """When a 1-D branch sits beside a second 1-D branch across a void, bandwidth stays on the first peak (not global argmax)."""
    # 1-D root segment [0, 0.35] along x separated by a 0.35 void from a parallel 1-D segment
    x1 = np.linspace(0.0, 0.35, 16)
    branch1 = np.column_stack([x1, np.zeros_like(x1)])
    x2 = np.linspace(-0.2, 0.55, 45)
    branch2 = np.vstack([
        np.column_stack([x2, np.full_like(x2, 0.35)]),
        np.column_stack([x2, np.full_like(x2, 0.42)]),
    ])
    Z = np.vstack([branch1, branch2])
    mass = np.full(len(Z), 1.0 / len(Z))
    eps_a, _, D2 = local_berry_harlim_bandwidths(Z, mass, eps_fallback=0.04, sigma_mp2=1e-4)
    # Confirm global argmax of d_a at branch1[0] lies at a strictly larger scale (across the void)
    lo = max(1e-10, 0.5 * 1e-4, float(np.percentile(np.min(np.where(D2 > 1e-12, D2, np.inf), axis=1), 1.0)) * 0.25)
    eg = np.geomspace(lo, max(lo * 10.0, 0.04 * 16.0), 48)
    S = np.exp(-D2[0, :, None] / (4.0 * eg[None, :])).T @ mass
    da = 2.0 * np.gradient(np.log(np.maximum(S, 1e-300)), np.log(eg))
    eps_argmax = float(eg[int(np.argmax(da))])
    assert eps_a[0] < 0.5 * eps_argmax, f"Expected first-peak eps ({eps_a[0]:.5f}) << argmax eps ({eps_argmax:.5f})"


def test_varadhan_resolvent_pseudotime_laziness_and_asymmetric_cycle():
    """Rooted pseudotime on a 3:1 asymmetric bottlenecked cycle stays well-ordered and strictly permutation-invariant."""
    rng = np.random.default_rng(77)
    th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    Z = np.column_stack([3.0 * np.cos(th), np.sin(th)])
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.03, (len(th), 15))
    d_true = np.minimum(th, 2.0 * np.pi - th)
    m0 = Rheon(device="cpu", random_state=0).fit(X, root=0)
    assert not m0.abstained_
    rho = float(spearmanr(d_true, m0.pseudotime_)[0])
    assert rho > 0.90, f"Asymmetric cycle rooted Spearman too low: {rho}"
    perm = rng.permutation(len(X))
    inv_p = np.argsort(perm)
    mp = Rheon(device="cpu", random_state=0).fit(X[perm], root=int(inv_p[0]))
    assert float(np.nanmax(np.abs(m0.pseudotime_ - mp.pseudotime_[inv_p]))) < 1e-10
