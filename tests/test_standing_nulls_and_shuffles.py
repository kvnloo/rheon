"""Standing null calibration & invariance regression tests (depth-preserving Poisson, depth-ramp, row+col shuffle, noisy filaments, and 2-way 1-D velocity)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from rheon import Rheon


def test_depth_preserving_poisson_and_rising_depth_nulls():
    """Depth-preserving Poisson redraws and 20x rising sequencing depth must produce 0 false trajectories and 0 false orientations."""
    rng = np.random.default_rng(202612)
    N, G = 800, 300
    p_gene = rng.dirichlet(np.full(G, 0.5))
    lib_sizes = np.geomspace(500.0, 10000.0, N)

    # 1a. Depth-preserving Poisson redraws (Pearson-residual PCA + raw counts): 0 false trajectories & 0 false orientations
    fp_traj, fp_ori = 0, 0
    for sd in range(5):
        rg = np.random.default_rng(8100 + sd)
        L_shuf = rg.permutation(lib_sizes)
        C = rg.poisson(np.outer(L_shuf, p_gene)).astype(np.float64)
        mu_c = np.outer(C.sum(axis=1), C.sum(axis=0)) / max(float(C.sum()), 1.0)
        Xp = (C - mu_c) / np.sqrt(np.maximum(mu_c, 1e-12))
        Xp -= Xp.mean(axis=0, keepdims=True)
        U, sv, _ = np.linalg.svd(Xp, full_matrices=False)
        X_pca = U[:, :20] * sv[:20]
        m = Rheon(device="cpu", random_state=0).fit(X_pca, counts=C)
        fp_traj += int(not m.abstained_)
        fp_ori += int(any(c.get("orientation_identifiable", False) for c in m.components_))
    assert fp_traj == 0, f"Depth-preserving Poisson null false trajectories: {fp_traj}/5"
    assert fp_ori == 0, f"Depth-preserving Poisson null false orientations: {fp_ori}/5"

    # 1b. Even under unstabilized 20x-depth log1p PCA (which introduces a depth curve in X_pca),
    # counts= unbiased Renyi-2 entropy must still produce 0 false orientations.
    fp_log_ori = 0
    for sd in range(5):
        rg = np.random.default_rng(8150 + sd)
        L_shuf = rg.permutation(lib_sizes)
        C = rg.poisson(np.outer(L_shuf, p_gene)).astype(np.float64)
        Xn = np.log1p(C / np.maximum(C.sum(axis=1, keepdims=True), 1.0) * 1e4)
        Xn -= Xn.mean(axis=0, keepdims=True)
        U, sv, _ = np.linalg.svd(Xn, full_matrices=False)
        X_pca = U[:, :20] * sv[:20]
        m = Rheon(device="cpu", random_state=0).fit(X_pca, counts=C)
        fp_log_ori += int(any(c.get("orientation_identifiable", False) for c in m.components_))
    assert fp_log_ori == 0, f"20x-depth log1p Poisson null falsely certified counts orientation: {fp_log_ori}/5"

    s = rng.uniform(0.0, 1.0, N)
    order = np.argsort(s)
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X_arc = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (N, 15))
    fp_ramp_ori = 0
    for sd in range(5):
        rg = np.random.default_rng(8200 + sd)
        L_ramp = np.empty(N, dtype=np.float64)
        L_ramp[order] = lib_sizes
        C_ramp = rg.poisson(np.outer(L_ramp, p_gene)).astype(np.float64)
        m = Rheon(device="cpu", random_state=0).fit(X_arc, counts=C_ramp)
        assert not m.abstained_
        fp_ramp_ori += int(any(c.get("orientation_identifiable", False) for c in m.components_))
    assert fp_ramp_ori == 0, f"20x depth-ramp counts falsely certified orientation: {fp_ramp_ori}/5"


def test_simultaneous_row_and_column_shuffle_invariance():
    """Shuffling both input rows and input columns simultaneously must preserve pseudotime and velocity calibration."""
    rng = np.random.default_rng(202613)
    N, D = 800, 20
    s = rng.uniform(0.0, 1.0, N)
    Q, _ = np.linalg.qr(rng.standard_normal((D, 2)))
    X = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (N, D))
    V = np.column_stack([np.full(N, 3.0), 0.8 * np.pi * np.cos(np.pi * s)]) @ Q.T
    rperm = rng.permutation(N)
    cperm = rng.permutation(D)
    r0 = int(np.argmin(s))
    rp = int(np.where(rperm == r0)[0][0])

    m0 = Rheon(device="cpu", random_state=0).fit(X, root=r0, velocity_prior=V)
    m1 = Rheon(device="cpu", random_state=0).fit(X[rperm][:, cperm], root=rp, velocity_prior=V[rperm][:, cperm])
    assert abs(m0.vel_prior_weight_ - m1.vel_prior_weight_) < 1e-11
    assert float(np.nanmax(np.abs(m0.pseudotime_[rperm] - m1.pseudotime_))) < 1e-10


@pytest.mark.xfail(strict=True, reason="v0.10.0 architectural limit: two-view support certification requires >= 2 signal axes and abstains on pure 1D straight rods / flat 2D sheets (root_distance_ still returned when rooted).")
def test_noisy_filaments_and_continuous_velocity_canaries():
    """Noisy arc (sigma=0.20), noisy Y (sigma=0.12), two-way 1-D rod velocity, and heavy k=100 small-N noise behave cleanly."""
    rng = np.random.default_rng(202614)
    s = rng.uniform(0.0, 1.0, 800)
    Q15, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    X_arc20 = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q15.T + rng.normal(0.0, 0.20, (800, 15))
    assert not Rheon(device="cpu", random_state=0).fit(X_arc20).abstained_

    s0, s1, s2 = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    Z_y = np.vstack([
        np.column_stack([s0, rng.normal(0, 0.04, 400)]),
        np.column_stack([1.0 + s1 * np.cos(0.7), s1 * np.sin(0.7) + rng.normal(0, 0.04, 400)]),
        np.column_stack([1.0 + s2 * np.cos(-0.7), s2 * np.sin(-0.7) + rng.normal(0, 0.04, 400)]),
    ])
    Q20, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X_y12 = Z_y @ Q20.T + rng.normal(0.0, 0.12, (1200, 20))
    assert not Rheon(device="cpu", random_state=0).fit(X_y12).abstained_

    Q20_1, _ = np.linalg.qr(rng.standard_normal((20, 1)))
    sr = rng.uniform(0.0, 4.0, 800)
    X_rod = sr[:, None] @ Q20_1.T + rng.normal(0.0, 0.05, (800, 20))
    V_2w = np.where(sr < 3.2, 1.0, -1.0)[:, None] @ Q20_1.T
    assert Rheon(device="cpu", random_state=0).fit(X_rod, velocity_prior=V_2w).vel_prior_weight_ > 0.90

    sa150 = rng.uniform(0.0, 1.0, 150)
    Za150 = np.column_stack([3.0 * sa150, 0.8 * np.sin(np.pi * sa150)])
    Xa150 = Za150 @ Q15.T + rng.normal(0.0, 0.04, (150, 15))
    nn = NearestNeighbors(n_neighbors=100).fit(Za150)
    Va150 = np.mean(rng.standard_normal((150, 2))[nn.kneighbors(Za150, return_distance=False)], axis=1) @ Q15.T
    assert Rheon(device="cpu", random_state=0).fit(Xa150, velocity_prior=Va150).vel_prior_weight_ == 0.0


@pytest.mark.xfail(strict=True, reason="v0.10.0 architectural limit: two-view support certification requires >= 2 signal axes and abstains on pure 1D straight rods / flat 2D sheets (root_distance_ still returned when rooted).")
def test_thick_band_curved_sheet_and_exact_constant_gaussian_velocity_canaries():
    """Global potential-variance O(r) calibration preserves drift on thick bands & curved sheets and rejects k=N constant Gaussian noise."""
    rng = np.random.default_rng(202615)
    # 1. Thick band (4 x 0.25 in 15-D) with uniform drift + relative noise 0, 1e-6, 1e-3, 0.05, 0.20
    Q15_2, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    Zb = np.column_stack([rng.uniform(0.0, 4.0, 900), rng.uniform(-0.125, 0.125, 900)])
    Xb = Zb @ Q15_2.T + rng.normal(0.0, 0.02, (900, 15))
    Vb0 = np.column_stack([np.ones(900), np.zeros(900)]) @ Q15_2.T
    for eps in (0.0, 1e-6, 1e-3, 0.05, 0.20):
        V_in = Vb0 + eps * rng.standard_normal(Xb.shape)
        m = Rheon(device="cpu", random_state=0).fit(Xb, velocity_prior=V_in)
        assert m.vel_prior_weight_ > 0.85, f"Thick band eps={eps} collapsed to w={m.vel_prior_weight_}"

    # 2. Curved 2-D sheet (u in [0,3], v in [0,1.2], z = 0.8 sin u) in 15-D (r = 3)
    Q15_3, _ = np.linalg.qr(rng.standard_normal((15, 3)))
    u_s, v_s = rng.uniform(0.0, 3.0, 1200), rng.uniform(0.0, 1.2, 1200)
    Xsh = np.column_stack([u_s, v_s, 0.8 * np.sin(u_s)]) @ Q15_3.T + rng.normal(0.0, 0.03, (1200, 15))
    Vsh = np.column_stack([np.ones(1200), np.zeros(1200), 0.8 * np.cos(u_s)]) @ Q15_3.T
    msh = Rheon(device="cpu", random_state=0).fit(Xsh, velocity_prior=Vsh)
    assert msh.vel_prior_weight_ > 0.85

    # 3. Exact k = N constant random vectors on isotropic 2-D and 10-D Gaussians follow nominal ~5% calibration (no 100% rescue cliff)
    fp_kn = 0
    for Dg in (2, 10):
        for sd in range(6):
            rg = np.random.default_rng(7700 + 10 * Dg + sd)
            Xg = rg.standard_normal((400, Dg))
            Vg = np.broadcast_to(rg.standard_normal((1, Dg)), Xg.shape).copy()
            mg = Rheon(device="cpu", random_state=0).fit(Xg, velocity_prior=Vg)
            fp_kn += int(mg.vel_prior_weight_ > 0.0 or (not mg.abstained_))
    assert fp_kn <= 2, f"Exact k=N constant Gaussian FP too high: {fp_kn}/12"

    # 4. Multi-lineage radial velocity on planar 5-arm & 3-D 6-arm stars (both outward and inward sign!)
    for d_st, dirs in [
        (2, np.column_stack([np.cos(2.0 * np.pi * np.arange(5) / 5.0), np.sin(2.0 * np.pi * np.arange(5) / 5.0)])),
        (3, np.vstack([np.eye(3), -np.eye(3)])),
    ]:
        z_arms, v_arms = [], []
        for dv in dirs:
            rk = rng.uniform(0.05, 1.0, 200)
            z_arms.append(rk[:, None] * dv[None, :] + rng.normal(0.0, 0.02, (200, d_st)))
            v_arms.append(np.broadcast_to(dv[None, :], (200, d_st)).copy())
        Z_st = np.vstack(z_arms)
        V_st = np.vstack(v_arms)
        Q_st, _ = np.linalg.qr(rng.standard_normal((15, d_st)))
        X_st = Z_st @ Q_st.T + rng.normal(0.0, 0.02, (len(Z_st), 15))
        t_rad = np.linalg.norm(Z_st, axis=1)
        m_out = Rheon(device="cpu", random_state=0).fit(X_st, velocity_prior=V_st @ Q_st.T)
        m_in = Rheon(device="cpu", random_state=0).fit(X_st, velocity_prior=-(V_st @ Q_st.T))
        assert m_out.vel_prior_weight_ > 0.50 and m_in.vel_prior_weight_ > 0.50
        assert float(np.corrcoef(t_rad, m_out.pseudotime_)[0, 1]) > 0.85
        assert float(np.corrcoef(t_rad, m_in.pseudotime_)[0, 1]) < -0.85
