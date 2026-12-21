"""Regression tests for AnnData integration edge cases in rheon.anndata_io."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon, embed_anndata


def _make_trajectory_pca(n_cells: int = 240, n_pcs: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, n_cells)
    z = np.column_stack([3.0 * s, 0.4 * np.sin(3.0 * s)])
    q, _ = np.linalg.qr(rng.normal(size=(n_pcs, 2)))
    x_pca = z @ q.T + rng.normal(0.0, 0.04, size=(n_cells, n_pcs))
    return s, z, x_pca


def _sc_norm_log1p(C, target_sum: float = 1e4):
    C_csr = sp.csr_matrix(C, dtype=np.float64)
    row_sums = np.asarray(C_csr.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0.0, target_sum / np.maximum(row_sums, 1.0), 0.0)
    X = sp.diags(inv) @ C_csr
    X.data = np.log1p(X.data).astype(np.float32)
    return X.tocsr()


def test_embed_anndata_root_cluster_key_validation_and_int_labels():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    _, _, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]
    int_clusters = np.array([0] * 100 + [1] * 100 + [2] * (n - 200), dtype=np.int64)
    ad = anndata.AnnData(
        X=np.zeros((n, 4), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cluster": pd.Series(["stem"] * 20 + ["mid"] * 100 + [pd.NA] * (n - 120), dtype="string"),
                "leiden_int": int_clusters,
            },
            index=[f"cell_{i}" for i in range(n)],
        ),
    )
    ad.obsm["X_pca"] = x_pca

    # Missing root_cluster_key must raise instead of silently falling back to obs_names
    with pytest.raises(ValueError, match="missing_col"):
        embed_anndata(ad, root="cell_0", root_cluster_key="missing_col", embedding_key=None, device="cpu", random_state=0)

    # Unmatched cluster value must raise naming both root and root_cluster_key
    with pytest.raises(ValueError, match="nonexistent_cluster.*cluster"):
        embed_anndata(ad, root="nonexistent_cluster", root_cluster_key="cluster", embedding_key=None, device="cpu", random_state=0)

    # Missing values in cluster column must not match literal "<NA>"
    with pytest.raises(ValueError, match="matched 0 cells"):
        embed_anndata(ad, root="<NA>", root_cluster_key="cluster", embedding_key=None, device="cpu", random_state=0)

    # Integer root with root_cluster_key must select cluster 2 (cells 200..239), not cell index 2
    _, m_int = embed_anndata(ad, root=2, root_cluster_key="leiden_int", embedding_key=None, device="cpu", random_state=0)
    m_ref = Rheon(device="cpu", random_state=0).fit(x_pca, root=(int_clusters == 2))
    assert np.allclose(m_int.pseudotime_, m_ref.pseudotime_, equal_nan=True)
    assert np.allclose(m_int.root_distance_, m_ref.root_distance_, equal_nan=True)

    # String root with integer cluster column remains supported
    _, m_str_int = embed_anndata(ad, root="2", root_cluster_key="leiden_int", embedding_key=None, device="cpu", random_state=0)
    assert np.allclose(m_str_int.root_distance_, m_ref.root_distance_, equal_nan=True)


def test_embed_anndata_duplicate_obs_names_root():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    _, _, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]

    # Contiguous duplicates: pd.Index.get_loc returns a slice
    names_contig = ["dup_root", "dup_root", "dup_root"] + [f"c_{i}" for i in range(3, n)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ad_contig = anndata.AnnData(X=np.zeros((n, 4), dtype=np.float32), obs=pd.DataFrame(index=names_contig))
    ad_contig.obsm["X_pca"] = x_pca
    _, m_contig = embed_anndata(ad_contig, root="dup_root", embedding_key=None, device="cpu", random_state=0)
    mask_contig = np.asarray(ad_contig.obs_names == "dup_root", dtype=bool)
    m_ref_contig = Rheon(device="cpu", random_state=0).fit(x_pca, root=mask_contig)
    assert np.allclose(m_contig.pseudotime_, m_ref_contig.pseudotime_, equal_nan=True)
    assert np.allclose(m_contig.root_distance_, m_ref_contig.root_distance_, equal_nan=True)

    # Non-contiguous duplicates: pd.Index.get_loc returns a boolean ndarray
    names_noncontig = [f"c_{i}" for i in range(n)]
    names_noncontig[0] = "dup_root"
    names_noncontig[5] = "dup_root"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ad_nc = anndata.AnnData(X=np.zeros((n, 4), dtype=np.float32), obs=pd.DataFrame(index=names_noncontig))
    ad_nc.obsm["X_pca"] = x_pca
    _, m_nc = embed_anndata(ad_nc, root="dup_root", embedding_key=None, device="cpu", random_state=0)
    mask_nc = np.asarray(ad_nc.obs_names == "dup_root", dtype=bool)
    m_ref_nc = Rheon(device="cpu", random_state=0).fit(x_pca, root=mask_nc)
    assert np.allclose(m_nc.pseudotime_, m_ref_nc.pseudotime_, equal_nan=True)
    assert np.allclose(m_nc.root_distance_, m_ref_nc.root_distance_, equal_nan=True)


def test_embed_anndata_nullable_obs_columns():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    # 1. Nullable Int64 obs["total_counts"] preserves Poisson depth-null abstention
    rng = np.random.default_rng(202604)
    n_cells, n_genes = 500, 250
    u = np.linspace(0.0, 1.0, n_cells)
    L = 500.0 * (20.0 ** u)
    p_g = rng.dirichlet(np.full(n_genes, 0.5))
    C = sp.csr_matrix(rng.poisson(np.outer(L, p_g)).astype(np.float32))
    X_nl = _sc_norm_log1p(C)
    Xc = X_nl.toarray() - X_nl.toarray().mean(0, keepdims=True)
    U, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    X_pca_null = U[:, :16] * sv[:16]
    totals_int = np.asarray(C.sum(axis=1)).ravel().astype(np.int64)

    ad_int64 = anndata.AnnData(X=X_nl.copy())
    ad_int64.obsm["X_pca"] = X_pca_null
    ad_int64.obs["total_counts"] = pd.Series(totals_int, index=ad_int64.obs_names, dtype="Int64")
    _, m_int64 = embed_anndata(ad_int64, embedding_key=None, device="cpu", random_state=0)
    assert m_int64.abstained_ is True
    assert m_int64.count_mode_ == "inverted_obs_total"
    assert ad_int64.uns["rheon"]["counts_source"] == "X+obs['total_counts']"

    # 2. Nullable boolean total_counts is skipped in favor of next numeric Float64 key
    ad_bool = anndata.AnnData(X=X_nl.copy())
    ad_bool.obsm["X_pca"] = X_pca_null
    ad_bool.obs["total_counts"] = pd.Series([True] * n_cells, index=ad_bool.obs_names, dtype="boolean")
    ad_bool.obs["n_counts"] = pd.Series(totals_int.astype(np.float64), index=ad_bool.obs_names, dtype="Float64")
    _, m_bool = embed_anndata(ad_bool, embedding_key=None, device="cpu", random_state=0)
    assert m_bool.abstained_ is True
    assert m_bool.count_mode_ == "inverted_obs_total"
    assert ad_bool.uns["rheon"]["counts_source"] == "X+obs['n_counts']"

    # 3. Object-dtype time_key with pd.NA unlabeled cells converts cleanly to NaN
    s, _, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]
    time_vals = [float(round(v * 2)) if i % 5 != 0 else pd.NA for i, v in enumerate(s)]
    pot_vals = list(1.0 - s)

    ad_tp = anndata.AnnData(X=np.zeros((n, 4), dtype=np.float32))
    ad_tp.obsm["X_pca"] = x_pca
    ad_tp.obs["stage"] = pd.Series(time_vals, index=ad_tp.obs_names, dtype="object")
    ad_tp.obs["potency"] = pd.Series(pot_vals, index=ad_tp.obs_names, dtype="Float64")
    _, m_tp = embed_anndata(ad_tp, time_key="stage", potency_key="potency", embedding_key=None, device="cpu", random_state=0)

    t_ref = np.array([np.nan if v is pd.NA else float(v) for v in time_vals], dtype=np.float64)
    p_ref = np.asarray(pot_vals, dtype=np.float64)
    m_ref = Rheon(device="cpu", random_state=0).fit(x_pca, time_labels=t_ref, potency_prior=p_ref)
    assert np.allclose(m_tp.pseudotime_, m_ref.pseudotime_, equal_nan=True)


def test_embed_anndata_embedding_key_removeprefix():
    anndata = pytest.importorskip("anndata")
    s, z, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]

    for key, expected_obsm in [
        ("X_umap_X_v2", "rheon_velocity_umap_X_v2"),
        ("latent_X_umap", "rheon_velocity_latent_X_umap"),
    ]:
        ad = anndata.AnnData(X=np.zeros((n, 4), dtype=np.float32))
        ad.obsm["X_pca"] = x_pca
        ad.obsm[key] = z
        ad, _ = embed_anndata(ad, use_rep="X_pca", embedding_key=key, root=int(np.argmin(s)), device="cpu", random_state=0)
        assert expected_obsm in ad.obsm
        assert ad.obsm[expected_obsm].shape == z.shape
        assert np.all(np.isfinite(ad.obsm[expected_obsm]))
