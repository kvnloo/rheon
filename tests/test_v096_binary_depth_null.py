
"""Permanent regression tests for v0.9.6: Bernoulli-saturation binary 0/1 compositional depth null."""
from __future__ import annotations
import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon
from rheon.drivers import resolve_counts_matrix, shannon_transcriptional_entropy
from rheon.counts_null import _is_poisson_compositional_null


def _pca(M, n_pcs: int = 20) -> np.ndarray:
    X = M.toarray().astype(np.float64) if sp.issparse(M) else np.asarray(M, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    k = min(n_pcs, U.shape[1])
    return U[:, :k] * s[:k]


def _norm_log1p(M, target: float = 1e4) -> np.ndarray:
    X = M.toarray().astype(np.float64) if sp.issparse(M) else np.asarray(M, dtype=np.float64)
    L = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(target * X / L)


def test_binary_01_20x_rising_depth_null_abstains_dense_sparse_and_normalized():
    """20x rising-depth binarized Poisson null abstains 0/10 on PCA(B), PCA(log1p(norm(B))), CSR, and binary transforms."""
    fp_b = 0
    fp_nlb = 0
    fp_csr = 0
    for sd in range(10):
        rng = np.random.default_rng(202600 + sd)
        N, G = 800, 400
        u = np.linspace(0.0, 1.0, N)
        L = 500.0 * (20.0 ** u)
        p_g = rng.dirichlet(np.full(G, 0.5))
        B = (rng.poisson(np.outer(L, p_g)) > 0).astype(np.float32)
        Xb = _pca(B, 20)
        Xnlb = _pca(_norm_log1p(B), 20)

        with pytest.warns(UserWarning, match="binary"):
            m_b = Rheon(device="cpu", random_state=0).fit(Xb, counts=B)
        with pytest.warns(UserWarning, match="binary"):
            m_nlb = Rheon(device="cpu", random_state=0).fit(Xnlb, counts=B)
        with pytest.warns(UserWarning, match="binary"):
            m_csr = Rheon(device="cpu", random_state=0).fit(Xb, counts=sp.csr_matrix(B))

        assert m_b.count_mode_ == "binary_01"
        assert m_nlb.count_mode_ == "binary_01"
        assert m_csr.count_mode_ == "binary_01"
        fp_b += int(not m_b.abstained_)
        fp_nlb += int(not m_nlb.abstained_)
        fp_csr += int(not m_csr.abstained_)

        if sd == 0:
            Lb = np.maximum(B.sum(axis=1, keepdims=True), 1.0)
            Bn = (1e4 * B / Lb).astype(np.float32)
            for mat in (B.astype(bool), B.astype(np.int32), np.log1p(B), Bn, np.log1p(Bn)):
                with pytest.warns(UserWarning, match="binary"):
                    mt = Rheon(device="cpu", random_state=0).fit(Xb, counts=mat)
                assert mt.abstained_ is True and mt.count_mode_ == "binary_01"
                res = resolve_counts_matrix(mat, warn=False)
                assert res.mode == "binary_01" and res.is_usable is False
                assert bool(np.all(np.isnan(shannon_transcriptional_entropy(mat))))

    assert fp_b == 0
    assert fp_nlb == 0
    assert fp_csr == 0


def test_binary_01_active_trajectories_and_independent_modality_stay_active():
    """True binary 1-D, bifurcating, sparse scATAC-like, weak, and independent trajectories stay 100% active."""
    rng = np.random.default_rng(777)
    N, G = 800, 500
    t = rng.uniform(0.0, 1.0, N)
    L = rng.uniform(300.0, 3000.0, N)

    # 1. Binary 1-D wave
    centers = np.linspace(0.0, 1.0, G)
    r_1d = np.exp(-((t[:, None] - centers[None, :]) ** 2) / (2.0 * 0.25 ** 2)) + 0.05
    B_1d = (rng.poisson(L[:, None] * (r_1d / r_1d.sum(1, keepdims=True))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_1d = Rheon(device="cpu", random_state=0).fit(_pca(B_1d, 20), counts=B_1d)
    assert m_1d.abstained_ is False

    # 2. Binary bifurcation
    br = rng.integers(0, 2, N)
    r_bf = np.full((N, G), 0.1)
    r_bf[:, : G // 3] += 3.0 * np.exp(-((t[:, None] - 0.15) ** 2) / 0.05)
    r_bf[:, G // 3 : 2 * G // 3] += 3.0 * ((br == 0)[:, None]) * np.maximum(t[:, None] - 0.3, 0.0)
    r_bf[:, 2 * G // 3 :] += 3.0 * ((br == 1)[:, None]) * np.maximum(t[:, None] - 0.3, 0.0)
    B_bf = (rng.poisson(L[:, None] * (r_bf / r_bf.sum(1, keepdims=True))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_bf = Rheon(device="cpu", random_state=0).fit(_pca(B_bf, 20), counts=B_bf)
    assert m_bf.abstained_ is False

    # 3. Sparse scATAC-like binary trajectory (CSR)
    c_at = np.linspace(0.0, 1.0, 2500)
    r_at = np.exp(-((t[:, None] - c_at[None, :]) ** 2) / (2.0 * 0.20 ** 2)) + 0.05
    B_at = sp.csr_matrix(
        (rng.poisson(rng.uniform(150.0, 1500.0, N)[:, None] * (r_at / r_at.sum(1, keepdims=True))) > 0).astype(np.float32)
    )
    with pytest.warns(UserWarning, match="binary"):
        m_at = Rheon(device="cpu", random_state=0).fit(_pca(B_at, 20), counts=B_at)
    assert m_at.abstained_ is False

    # 4. Independent trajectory paired with binary rising-depth null stays active (RV coupling safeguard)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X_indep = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.05, (N, 20))
    u = np.linspace(0.0, 1.0, N)
    B_null = (rng.poisson(np.outer(500.0 * (20.0 ** u), rng.dirichlet(np.full(400, 0.5)))) > 0).astype(np.float32)
    with pytest.warns(UserWarning, match="binary"):
        m_ind = Rheon(device="cpu", random_state=0).fit(X_indep, counts=B_null)
    assert m_ind.abstained_ is False


def test_binary_01_null_permutation_sparse_and_backed_h5ad_parity(tmp_path):
    """Bernoulli-saturation null is row/column permutation-invariant, sparse/dense-identical, and backed-h5ad exact."""
    rng = np.random.default_rng(202609)
    N, G = 400, 250
    u = np.linspace(0.0, 1.0, N)
    B = (rng.poisson(np.outer(400.0 * (20.0 ** u), rng.dirichlet(np.full(G, 0.5)))) > 0).astype(np.float32)
    Xb = _pca(B, 20)

    rp = rng.permutation(N)
    cp = rng.permutation(G)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r_dense = _is_poisson_compositional_null(Xb, B, seed=0)
        r_csr = _is_poisson_compositional_null(Xb, sp.csr_matrix(B), seed=0)
        r_perm = _is_poisson_compositional_null(Xb[rp], B[rp][:, cp], seed=0)
    assert r_dense["is_null"] is True
    assert r_csr["is_null"] is True
    assert r_perm["is_null"] is True
    assert abs(r_dense["poisson_mp_ratio"] - r_csr["poisson_mp_ratio"]) < 1e-12
    assert abs(r_dense["poisson_mp_ratio"] - r_perm["poisson_mp_ratio"]) < 1e-12
    assert abs(r_dense["counts_coupling_z"] - r_perm["counts_coupling_z"]) < 1e-10

    anndata = pytest.importorskip("anndata")
    p = tmp_path / "bin_backed.h5ad"
    anndata.AnnData(X=sp.csr_matrix(B)).write_h5ad(p)
    ab = anndata.read_h5ad(p, backed="r")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r_bk = _is_poisson_compositional_null(Xb, ab.X, seed=0)
        assert r_bk["is_null"] is True
        assert abs(r_dense["poisson_mp_ratio"] - r_bk["poisson_mp_ratio"]) < 1e-12
    finally:
        ab.file.close()


def test_binary_01_high_depth_50x_100x_rising_depth_abstains():
    """Exact uncapped cloglog MLE must abstain cleanly even at 50x and 100x depth ramps."""
    from rheon import Rheon

    for fold in (50.0, 100.0):
        rng = np.random.default_rng(int(fold) + 910)
        n, g = 500, 300
        L = np.geomspace(150.0, 150.0 * fold, n)
        p_g = rng.dirichlet(np.ones(g) * 0.5)
        C = rng.poisson(L[:, None] * p_g[None, :])
        B = (C > 0).astype(np.float32)
        Bc = B - B.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Bc, full_matrices=False)
        X = (U[:, :20] * S[:20]).astype(np.float64)
        m = Rheon(device="cpu", random_state=0).fit(X, counts=B)
        assert m.abstained_, f"False trajectory on {fold}x binary 0/1 rising-depth null!"
