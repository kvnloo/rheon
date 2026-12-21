"""Regression tests for canonical Otsu-deflated BH local sphericity and Poisson compositional null abstention."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon
import rheon.geometry as geom


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.04) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (len(Z), D))


def _log1p_pca(C, n_pcs: int = 30) -> np.ndarray:
    arr = C.toarray().astype(np.float64) if sp.issparse(C) else np.asarray(C, dtype=np.float64)
    rs = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    X = np.log1p(arr / rs * 1e4)
    X -= X.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    k = min(n_pcs, U.shape[1])
    return U[:, :k] * s[:k]


def test_otsu_within_variance_matches_gaussian_and_handles_ties():
    """Optimal 1-D 2-split matches 1 - 2/pi on N(0, 1) and is invariant to permutation, ties, and sign flip."""
    rng = np.random.default_rng(1001)
    t = rng.standard_normal(4000)
    w = np.full(len(t), 1.0 / len(t))
    t -= float(np.sum(w * t))
    vt = float(np.sum(w * t * t))
    vw = geom._otsu_within_variance(t, w, vt)
    assert abs(vw / vt - (1.0 - 2.0 / np.pi)) < 0.02

    # Exact ties with non-uniform weights remain strictly permutation- and sign-flip-invariant
    t_tie = np.array([-2.0, -2.0, 0.0, 0.0, 0.0, 3.0, 3.0])
    w_tie = np.array([0.05, 0.15, 0.10, 0.25, 0.05, 0.30, 0.10])
    t_tie = t_tie - float(np.sum(w_tie * t_tie))
    v_tie = float(np.sum(w_tie * t_tie * t_tie))
    ref = geom._otsu_within_variance(t_tie, w_tie, v_tie)
    for _ in range(10):
        perm = rng.permutation(len(t_tie))
        assert abs(geom._otsu_within_variance(t_tie[perm], w_tie[perm], v_tie) - ref) < 1e-14
    assert abs(geom._otsu_within_variance(-t_tie, w_tie, v_tie) - ref) < 1e-14


def test_multicluster_bimodal_trimodal_and_noisy_solids_abstain():
    """Canonical sphericity abstains across 40-seed 5-cluster, wide-separation bimodals/trimodals, and noisy solids."""
    # 40-seed overlapping 5-cluster isotropic mixture (previously 32-35/40)
    fp_5 = 0
    for sd in range(40):
        rg = np.random.default_rng(4800 + sd)
        centers = rg.standard_normal((5, 20))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        centers *= 2.8
        Xp = np.vstack([
            rg.standard_normal((sz, 20)) * 0.8 + centers[i]
            for i, sz in enumerate([500, 400, 300, 250, 200])
        ])
        st = geom.test_component_static_null(Xp, {"M_c": 100, "force_mp_static": False}, seed=0)
        fp_5 += int(not st["is_static"])
    assert fp_5 <= 1, f"5-cluster false actives: {fp_5}/40"

    rng = np.random.default_rng(1002)
    # Bimodal up to separation 10 (including 2-D without MP noise tail and unequal variances)
    for sep in (2.5, 3.5, 4.5, 6.0, 10.0):
        Xb = np.vstack([rng.standard_normal((600, 10)), rng.standard_normal((600, 10)) + np.array([sep] + [0.0] * 9)])
        assert geom.test_component_static_null(Xb, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]
    for sep in (3.5, 4.5, 6.0):
        Xb2 = np.vstack([rng.standard_normal((600, 2)), rng.standard_normal((600, 2)) + np.array([sep, 0.0])])
        assert geom.test_component_static_null(Xb2, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]
    Xuv = np.vstack([rng.standard_normal((600, 10)) * 0.6, rng.standard_normal((600, 10)) * 1.5 + np.array([5.0] + [0.0] * 9)])
    assert geom.test_component_static_null(Xuv, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]

    # 3-mode collinear Gaussian lines (3 seeds each at sep 4, 5, 6)
    for sep in (4.0, 5.0, 6.0):
        for sd in range(3):
            rg = np.random.default_rng(1100 + int(sep * 10) * 10 + sd)
            X3 = np.vstack([rg.standard_normal((500, 10)) + np.array([k * sep] + [0.0] * 9) for k in (-1, 0, 1)])
            assert geom.test_component_static_null(X3, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]

    # Noisy embedded uniform disk and cube
    u = np.sqrt(rng.uniform(0.0, 1.0, 1200))
    th = rng.uniform(0.0, 2.0 * np.pi, 1200)
    dk = np.column_stack([u * np.cos(th), u * np.sin(th)])
    for sig in (0.10, 0.25):
        assert geom.test_component_static_null(_embed(dk, 15, rng, sig), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]
        cb = rng.uniform(-1.0, 1.0, (1200, 3))
        assert geom.test_component_static_null(_embed(cb, 15, rng, sig), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]


def test_bridged_blobs_noisy_filaments_and_stars_remain_active():
    """Blobs joined by a 20% bridge, noisy arcs (sigma=0.20), noisy Y (sigma=0.12), and 7-arm stars remain active."""
    rng = np.random.default_rng(1003)
    for sep, w_br in ((8.0, 0.35), (6.0, 0.35)):
        b1 = rng.standard_normal((600, 10))
        b2 = rng.standard_normal((600, 10)) + np.array([sep] + [0.0] * 9)
        t = rng.uniform(0.0, sep, 300)
        br = np.column_stack([t, rng.normal(0.0, w_br, (300, 9))])
        assert not geom.test_component_static_null(np.vstack([b1, b2, br]), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]

    for sd in range(5):
        rg = np.random.default_rng(1200 + sd)
        s = rg.uniform(0.0, 1.0, 800)
        Xa = _embed(np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]), 15, rg, 0.20)
        assert not geom.test_component_static_null(Xa, {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]
        s0, s1, s2 = rg.uniform(0, 1, 400), rg.uniform(0, 1, 400), rg.uniform(0, 1, 400)
        Zy = np.vstack([
            np.column_stack([s0, rg.normal(0, 0.04, 400)]),
            np.column_stack([1.0 + s1 * np.cos(0.7), s1 * np.sin(0.7) + rg.normal(0, 0.04, 400)]),
            np.column_stack([1.0 + s2 * np.cos(-0.7), s2 * np.sin(-0.7) + rg.normal(0, 0.04, 400)]),
        ])
        assert not geom.test_component_static_null(_embed(Zy, 20, rg, 0.12), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]

    arms = [
        np.column_stack([r * np.cos(2.0 * np.pi * k / 7.0), r * np.sin(2.0 * np.pi * k / 7.0)])
        for k in range(7)
        for r in [rng.uniform(0.0, 1.0, 300)]
    ]
    assert not geom.test_component_static_null(_embed(np.vstack(arms), 15, rng, 0.03), {"M_c": 100, "force_mp_static": False}, seed=0)["is_static"]


def test_poisson_compositional_null_log1p_redraw_thinning_and_safeguards():
    """With counts=, log1p PCA of Poisson redraws and binomial thinning abstain; independent/real/fractional/rooted stay active."""
    rng = np.random.default_rng(1004)
    N, G = 900, 600
    w_z = 1.0 / (np.arange(1, G + 1, dtype=np.float64) ** 1.2)
    p_gene = w_z / w_z.sum()
    L = np.geomspace(300.0, 12000.0, N)
    C_red = sp.csr_matrix(rng.poisson(np.outer(L, p_gene)).astype(np.float32))
    Xp_red = _log1p_pca(C_red, n_pcs=30)

    m_red = Rheon(device="cpu", random_state=0).fit(Xp_red, counts=C_red)
    assert m_red.abstained_ is True

    # Row + column permutation invariance & un-canonicalized duplicate-entry CSR parity
    rp = rng.permutation(N)
    cp = rng.permutation(G)
    st0 = geom.test_component_static_null(Xp_red, {"M_c": 100, "force_mp_static": False}, seed=0, counts=C_red)
    st1 = geom.test_component_static_null(Xp_red[rp], {"M_c": 100, "force_mp_static": False}, seed=0, counts=C_red[rp][:, cp])
    assert st0["is_static"] is True and st1["is_static"] is True
    assert st0["reason"] == "poisson_compositional_null"
    assert abs(st0["poisson_mp_ratio"] - st1["poisson_mp_ratio"]) < 1e-4

    # 20x binomial thinning of a single cell
    c_one = rng.poisson(20000.0 * p_gene).astype(np.int64)
    C_thin = sp.csr_matrix(rng.binomial(c_one[None, :], np.geomspace(0.05, 1.0, N)[:, None]).astype(np.float32))
    Xp_thin = _log1p_pca(C_thin, n_pcs=30)
    assert Rheon(device="cpu", random_state=0).fit(Xp_thin, counts=C_thin).abstained_ is True

    # 2-level discrete depth (rank-deficient cubic polynomial QR) remains permutation-invariant
    L2 = np.where(np.arange(N) < N // 2, 500.0, 8000.0)
    C2 = sp.csr_matrix(rng.poisson(np.outer(L2, p_gene)).astype(np.float32))
    Xp2 = _log1p_pca(C2, n_pcs=30)
    assert geom.test_component_static_null(Xp2, {"M_c": 100, "force_mp_static": False}, seed=0, counts=C2)["is_static"]
    assert geom.test_component_static_null(Xp2[rp], {"M_c": 100, "force_mp_static": False}, seed=0, counts=C2[rp])["is_static"]

    # Independent real trajectory + tiny null RNA noise concatenated stays active (residual manifold check)
    s_ind = rng.uniform(0.0, 1.0, N)
    X_ind = _embed(np.column_stack([3.0 * s_ind, 0.8 * np.sin(np.pi * s_ind)]), 15, rng, 0.04)
    X_mix = np.hstack([X_ind, Xp_red[:, :5] * 0.05])
    assert not geom.test_component_static_null(X_mix, {"M_c": 100, "force_mp_static": False}, seed=0, counts=C_red)["is_static"]

    # Explicit root still abstains on pure Poisson compositional null (v0.8.1 rooted static-null contract)
    assert Rheon(device="cpu", random_state=0).fit(Xp_thin, root=0, counts=C_thin).abstained_

    # Exact log1p(normalize_total) is algebraically inverted to exact UMI counts and abstains identically;
    # an uninvertible continuous fractional matrix emits a UserWarning and returns is_null=False.
    C_frac = np.log1p(C_thin.toarray() / np.maximum(C_thin.toarray().sum(axis=1, keepdims=True), 1.0) * 1e4)
    assert geom._is_poisson_compositional_null(Xp_thin, C_frac, seed=0)["is_null"] is True
    C_uninv = C_frac + rng.uniform(0.01, 0.05, size=C_frac.shape)
    with pytest.warns(UserWarning, match="unrecoverable"):
        assert not geom._is_poisson_compositional_null(Xp_thin, C_uninv, seed=0)["is_null"]

    # Real 1-D biological trajectory with 20x depth ramp stays active
    s_bio = rng.uniform(0.0, 1.0, N)
    p_bio = np.tile(p_gene, (N, 1))
    de = np.where(p_gene > 5e-4)[0][:120]
    half = len(de) // 2
    p_bio[:, de[:half]] *= 1.0 + 3.0 * s_bio[:, None]
    p_bio[:, de[half:]] *= 1.0 + 3.0 * (1.0 - s_bio)[:, None]
    p_bio /= p_bio.sum(axis=1, keepdims=True)
    L_bio = np.empty(N)
    L_bio[np.argsort(s_bio)] = L
    C_bio = sp.csr_matrix(rng.poisson(L_bio[:, None] * p_bio).astype(np.float32))
    Xp_bio = _log1p_pca(C_bio, n_pcs=30)
    assert not Rheon(device="cpu", random_state=0).fit(Xp_bio, counts=C_bio).abstained_

    # Duplicate-entry un-canonicalized CSR is summed before UMI inspection
    rows_d, cols_d = np.nonzero(C_red)
    vals_d = C_red[rows_d, cols_d].A1.astype(np.int64)
    r_rep = np.repeat(rows_d, vals_d)
    c_rep = np.repeat(cols_d, vals_d)
    C_dup = sp.csr_matrix((np.ones(len(r_rep), dtype=np.float32), (r_rep, c_rep)), shape=C_red.shape)
    C_dup.has_canonical_format = False
    assert geom._is_poisson_compositional_null(Xp_red, C_dup, seed=0)["is_null"] is True


def test_poisson_compositional_null_backed_h5ad_parity(tmp_path):
    """Backed AnnData CSR matches in-memory CSR for Poisson compositional null abstention."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(1005)
    N, G = 400, 300
    p_g = rng.dirichlet(np.full(G, 0.5))
    L = np.geomspace(300.0, 12000.0, N)
    C = sp.csr_matrix(rng.poisson(np.outer(L, p_g)).astype(np.float32))
    Xp = _log1p_pca(C, n_pcs=20)
    h5 = tmp_path / "counts_backed.h5ad"
    anndata.AnnData(X=C).write_h5ad(h5)
    ab = anndata.read_h5ad(h5, backed="r")
    try:
        r_mem = geom._is_poisson_compositional_null(Xp, C, seed=0)
        r_bk = geom._is_poisson_compositional_null(Xp, ab.X, seed=0)
        assert r_mem["is_null"] is True and r_bk["is_null"] is True
        assert abs(r_mem["poisson_mp_ratio"] - r_bk["poisson_mp_ratio"]) < 1e-12
    finally:
        ab.file.close()
