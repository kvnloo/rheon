"""Regression tests for finite-fourth-moment Student-t robust static-null testing."""
from __future__ import annotations

import numpy as np

from rheon import Rheon
import rheon.geometry as geom


def test_student_t_ecme_gaussian_and_disk_return_none():
    """Sub-Gaussian and Gaussian clouds hit the nu -> inf Gaussian limit and skip re-SVD."""
    rng = np.random.default_rng(101)
    for X in (
        rng.standard_normal((1200, 30)),
        np.column_stack(
            [
                np.sqrt(rng.uniform(0.0, 1.0, 1200)) * np.cos(th := rng.uniform(0.0, 2.0 * np.pi, 1200)),
                np.sqrt(rng.uniform(0.0, 1.0, 1200)) * np.sin(th),
            ]
        ),
    ):
        gd = geom.gavish_donoho_denoise(X, max_rows=len(X), seed=0, device="cpu")
        assert geom._fit_student_t_precision_weights(X, gd["mean"], gd["s"]) is None


def test_student_t_ecme_exact_symmetries_and_convergence():
    """Precision weights and static-null ratio are invariant to perm, rot, scale, shift, and zero-padding."""
    rng = np.random.default_rng(102)
    X = rng.standard_normal((800, 20))
    # Inject 2% rare-gene-like spikes along 4 axes
    for j in range(4):
        idx = rng.choice(800, 16, replace=False)
        X[idx, j] += 35.0
    perm = rng.permutation(800)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))

    gd0 = geom.gavish_donoho_denoise(X, max_rows=800, seed=0, device="cpu")
    res0 = geom._fit_student_t_precision_weights(X, gd0["mean"], gd0["s"])
    assert res0 is not None
    mu0, w0 = res0

    # Self-stopping fixed-point convergence (200 vs 400 max_iter)
    res400 = geom._fit_student_t_precision_weights(X, gd0["mean"], gd0["s"], max_iter=400)
    assert res400 is not None
    assert np.max(np.abs(w0 - res400[1])) < 1e-8

    st0 = geom.test_component_static_null(X, {"M_c": 100, "force_mp_static": False}, seed=0)
    stp = geom.test_component_static_null(X[perm], {"M_c": 100, "force_mp_static": False}, seed=0)
    str_ = geom.test_component_static_null(X @ Q, {"M_c": 100, "force_mp_static": False}, seed=0)
    sts = geom.test_component_static_null(X * 1e-3 + 250.0, {"M_c": 100, "force_mp_static": False}, seed=0)
    stz = geom.test_component_static_null(
        np.hstack([X, np.zeros((800, 15))]), {"M_c": 100, "force_mp_static": False}, seed=0
    )
    assert st0["is_static"] is True
    for st in (stp, str_, sts, stz):
        assert st["is_static"] is True
        assert abs(float(st["local_sphericity_ratio"]) - float(st0["local_sphericity_ratio"])) < 1e-3


def test_rare_gene_spike_and_heavy_tail_nulls_abstain():
    """Isotropic clusters with pinched zero-inflated spike axes or heavy tails (Cauchy/t2/t3) abstain."""
    rng = np.random.default_rng(103)
    # 1. Pinched zero-inflated spike axes (mimicking analytic Pearson residuals)
    N, D = 2000, 40
    X_sp = rng.normal(0.0, 1.0, (N, D))
    for j in range(5):
        X_sp[:, j] *= 0.25  # 98% bulk pinched well below MP noise floor
        hit = rng.choice(N, 30, replace=False)
        X_sp[hit, j] = rng.uniform(15.0, 40.0, size=30)
        X_sp[:, j] -= X_sp[:, j].mean()
    m_sp = Rheon(device="cpu", random_state=0).fit(X_sp)
    assert m_sp.abstained_ is True

    # 2. Heavy-tailed radial scale mixtures (Cauchy, t_2, t_3) and heterogeneous-depth 2-scale mixture
    for df in (1.0, 2.0, 3.0):
        Xt = rng.standard_t(df, size=(1500, 30))
        st = geom.test_component_static_null(Xt, {"M_c": 100, "force_mp_static": False}, seed=0)
        assert st["is_static"] is True, f"False trajectory on Student-t(df={df})"

    q = np.linspace(0.1, 1.0, 1500)
    X_mix = rng.standard_normal((1500, 30)) * np.sqrt(q)[:, None]
    X_mix[rng.choice(1500, 25, replace=False), 0] += 30.0
    st_mix = geom.test_component_static_null(X_mix, {"M_c": 100, "force_mp_static": False}, seed=0)
    assert st_mix["is_static"] is True


def test_anisotropic_student_t_ellipsoid_and_minority_bridge_contract():
    """Moderate-rank anisotropic Student-t cloud abstains while 10% bridge and noisy Y stay active."""
    rng = np.random.default_rng(104)
    lams = np.geomspace(10.0, 1.0, 13)
    tau = rng.gamma(3.0, 1.0 / 3.0, size=(2000, 1))
    X_ell = np.hstack(
        [
            rng.standard_normal((2000, 13)) * np.sqrt(lams)[None, :] / np.sqrt(tau),
            rng.standard_normal((2000, 37)) * 0.5 / np.sqrt(tau),
        ]
    )
    st_ell = geom.test_component_static_null(X_ell, {"M_c": 100, "force_mp_static": False}, seed=0)
    assert st_ell["is_static"] is True

    # 10% bridge between two static blobs remains active
    n = 1200
    nb = int(0.10 * n)
    nc = (n - nb) // 2
    X1 = rng.normal(0.0, 0.7, (nc, 15))
    X1[:, 0] -= 2.5
    X2 = rng.normal(0.0, 0.7, (nc, 15))
    X2[:, 0] += 2.5
    Xb = rng.normal(0.0, 0.4, (nb, 15))
    Xb[:, 0] = rng.uniform(-2.5, 2.5, nb)
    assert Rheon(device="cpu", random_state=0).fit(np.vstack([X1, X2, Xb])).abstained_ is False

    # Noisy Y (sigma=0.12) embedded in 15D remains active
    s0, s1, s2 = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    Zy = np.vstack(
        [
            np.column_stack([s0, np.zeros(400)]),
            np.column_stack([1.0 + s1 * np.cos(0.7), s1 * np.sin(0.7)]),
            np.column_stack([1.0 + s2 * np.cos(-0.7), s2 * np.sin(-0.7)]),
        ]
    )
    Q, _ = np.linalg.qr(rng.standard_normal((15, 2)))
    assert Rheon(device="cpu", random_state=0).fit(Zy @ Q.T + rng.normal(0.0, 0.12, (1200, 15))).abstained_ is False

    # Full-rank hubbed 6-D star (no ambient padding) must not be pulled into the origin hub
    pts_s = [rng.normal(0.0, 0.12, (200, 6))]
    for j in range(6):
        ej = np.zeros(6)
        ej[j] = 1.0
        pts_s.append(rng.uniform(0.0, 3.0, (200, 1)) * ej + rng.normal(0.0, 0.15, (200, 6)))
    assert Rheon(device="cpu", random_state=0).fit(np.vstack(pts_s).astype(np.float32), root=0).abstained_ is False
