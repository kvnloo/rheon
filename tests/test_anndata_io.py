"""Regression tests for embed_anndata root resolution and nullable AnnData.obs dtypes."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon, embed_anndata


def _make_trajectory_pca(n: int = 240, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = np.linspace(0.0, 1.0, n)
    z = np.column_stack([s, 0.35 * np.sin(np.pi * s)])
    noise = rng.normal(0.0, 0.03, size=(n, 6))
    x_pca = np.hstack([z, noise])
    return s, z, x_pca


def _sc_norm_log1p(C: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    rs = np.asarray(C.sum(axis=1)).ravel().astype(np.float64)
    inv = np.where(rs > 0, target_sum / np.maximum(rs, 1.0), 0.0)
    X = sp.diags(inv) @ C.astype(np.float64)
    X = X.tocsr()
    X.data = np.log1p(X.data)
    return X.astype(np.float32)


def test_embed_anndata_root_cluster_key_validation():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    _, _, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]
    int_clusters = np.array([0] * 100 + [1] * 100 + [2] * (n - 200), dtype=np.int64)
    ad = anndata.AnnData(
        X=np.zeros((n, 4), dtype=np.float32),
        obs=pd.DataFrame(
            {
                "cluster": pd.array(["stem"] * 20 + ["mid"] * 100 + [pd.NA] * (n - 120), dtype="string"),
                "leiden_int": int_clusters,
            },
            index=[f"cell_{i}" for i in range(n)],
        ),
    )
    ad.obsm["X_pca"] = x_pca

    # Missing or non-string/unhashable root_cluster_key raises ValueError instead of falling back or TypeError
    with pytest.raises(ValueError, match="missing_col"):
        embed_anndata(ad, root="cell_0", root_cluster_key="missing_col", embedding_key=None, device="cpu", random_state=0)
    with pytest.raises(ValueError, match="root_cluster_key"):
        embed_anndata(ad, root="stem", root_cluster_key=["cluster"], embedding_key=None, device="cpu", random_state=0)

    # Unmatched cluster value raises naming both root and root_cluster_key
    with pytest.raises(ValueError, match="nonexistent_cluster.*cluster"):
        embed_anndata(ad, root="nonexistent_cluster", root_cluster_key="cluster", embedding_key=None, device="cpu", random_state=0)

    # Positive cluster match on nullable string column matches direct boolean mask fit, while "<NA>" matches 0 cells
    _, m_stem = embed_anndata(ad, root="stem", root_cluster_key="cluster", embedding_key=None, device="cpu", random_state=0)
    m_ref_stem = Rheon(device="cpu", random_state=0).fit(x_pca, root=(np.arange(n) < 20))
    assert np.allclose(m_stem.root_distance_, m_ref_stem.root_distance_, equal_nan=True)
    with pytest.raises(ValueError, match="matched 0 cells"):
        embed_anndata(ad, root="<NA>", root_cluster_key="cluster", embedding_key=None, device="cpu", random_state=0)

    # String root against integer cluster column selects the cluster
    _, m_str_int = embed_anndata(ad, root="2", root_cluster_key="leiden_int", embedding_key=None, device="cpu", random_state=0)
    m_ref_cluster = Rheon(device="cpu", random_state=0).fit(x_pca, root=(int_clusters == 2))
    assert np.allclose(m_str_int.root_distance_, m_ref_cluster.root_distance_, equal_nan=True)

    # Existing int cell-index and boolean-mask root behavior stays unchanged even if root_cluster_key is set
    _, m_int = embed_anndata(ad, root=2, root_cluster_key="leiden_int", embedding_key=None, device="cpu", random_state=0)
    m_ref_idx = Rheon(device="cpu", random_state=0).fit(x_pca, root=2)
    assert np.allclose(m_int.root_distance_, m_ref_idx.root_distance_, equal_nan=True)
    _, m_mask = embed_anndata(ad, root=(int_clusters == 2), root_cluster_key="leiden_int", embedding_key=None, device="cpu", random_state=0)
    assert np.allclose(m_mask.root_distance_, m_ref_cluster.root_distance_, equal_nan=True)


def test_embed_anndata_duplicate_obs_names_root():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    _, _, x_pca = _make_trajectory_pca()
    n = x_pca.shape[0]

    # Contiguous duplicates on monotonic sorted index: pd.Index.get_loc returns a slice
    names_contig = ["a_dup_root", "a_dup_root", "a_dup_root"] + [f"c_{i:04d}" for i in range(3, n)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ad_contig = anndata.AnnData(X=np.zeros((n, 4), dtype=np.float32), obs=pd.DataFrame(index=names_contig))
    assert isinstance(ad_contig.obs_names.get_loc("a_dup_root"), slice)
    ad_contig.obsm["X_pca"] = x_pca
    _, m_contig = embed_anndata(ad_contig, root="a_dup_root", embedding_key=None, device="cpu", random_state=0)
    mask_contig = np.asarray(ad_contig.obs_names == "a_dup_root", dtype=bool)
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
    assert isinstance(ad_nc.obs_names.get_loc("dup_root"), np.ndarray)
    ad_nc.obsm["X_pca"] = x_pca
    _, m_nc = embed_anndata(ad_nc, root="dup_root", embedding_key=None, device="cpu", random_state=0)
    mask_nc = np.asarray(ad_nc.obs_names == "dup_root", dtype=bool)
    m_ref_nc = Rheon(device="cpu", random_state=0).fit(x_pca, root=mask_nc)
    assert np.allclose(m_nc.pseudotime_, m_ref_nc.pseudotime_, equal_nan=True)
    assert np.allclose(m_nc.root_distance_, m_ref_nc.root_distance_, equal_nan=True)


def test_embed_anndata_nullable_and_categorical_obs_columns():
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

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

    # 1. Nullable Int64 obs["total_counts"] preserves Poisson depth-null abstention
    ad_int64 = anndata.AnnData(X=X_nl.copy())
    ad_int64.obsm["X_pca"] = X_pca_null
    ad_int64.obs["total_counts"] = pd.Series(totals_int, index=ad_int64.obs_names, dtype="Int64")
    _, m_int64 = embed_anndata(ad_int64, embedding_key=None, device="cpu", random_state=0)
    assert m_int64.abstained_ is True
    assert m_int64.count_mode_ == "inverted_obs_total"
    assert ad_int64.uns["rheon"]["counts_source"] == "X+obs['total_counts']"

    # 2. Nullable Int64 obs["total_counts"] containing pd.NA is skipped (no NaN leak, falls through to complete n_counts)
    totals_with_na = list(totals_int)
    totals_with_na[0] = pd.NA
    ad_na_only = anndata.AnnData(X=X_nl.copy())
    ad_na_only.obsm["X_pca"] = X_pca_null
    ad_na_only.obs["total_counts"] = pd.Series(totals_with_na, index=ad_na_only.obs_names, dtype="Int64")
    _, m_na_only = embed_anndata(ad_na_only, embedding_key=None, device="cpu", random_state=0)
    ad_no_obs = anndata.AnnData(X=X_nl.copy())
    ad_no_obs.obsm["X_pca"] = X_pca_null
    _, m_no_obs = embed_anndata(ad_no_obs, embedding_key=None, device="cpu", random_state=0)
    assert ad_na_only.uns["rheon"]["counts_source"] is None
    assert m_na_only.count_mode_ == "none"
    assert np.allclose(m_na_only.pseudotime_, m_no_obs.pseudotime_, equal_nan=True)
    assert np.all(np.isfinite(m_na_only.velocity_))

    ad_na_fb = anndata.AnnData(X=X_nl.copy())
    ad_na_fb.obsm["X_pca"] = X_pca_null
    ad_na_fb.obs["total_counts"] = pd.Series(totals_with_na, index=ad_na_fb.obs_names, dtype="Int64")
    ad_na_fb.obs["n_counts"] = pd.Series(totals_int.astype(np.float64), index=ad_na_fb.obs_names, dtype="Float64")
    _, m_na_fb = embed_anndata(ad_na_fb, embedding_key=None, device="cpu", random_state=0)
    assert m_na_fb.abstained_ is True
    assert m_na_fb.count_mode_ == "inverted_obs_total"
    assert ad_na_fb.uns["rheon"]["counts_source"] == "X+obs['n_counts']"

    # 3. Numeric Categorical obs["total_counts"] stays accepted; nullable boolean is skipped
    ad_cat = anndata.AnnData(X=X_nl.copy())
    ad_cat.obsm["X_pca"] = X_pca_null
    ad_cat.obs["total_counts"] = pd.Categorical(totals_int)
    _, m_cat = embed_anndata(ad_cat, embedding_key=None, device="cpu", random_state=0)
    assert m_cat.abstained_ is True
    assert m_cat.count_mode_ == "inverted_obs_total"
    assert ad_cat.uns["rheon"]["counts_source"] == "X+obs['total_counts']"

    ad_bool = anndata.AnnData(X=X_nl.copy())
    ad_bool.obsm["X_pca"] = X_pca_null
    ad_bool.obs["total_counts"] = pd.Series([True] * n_cells, index=ad_bool.obs_names, dtype="boolean")
    ad_bool.obs["n_counts"] = pd.Series(totals_int.astype(np.float64), index=ad_bool.obs_names, dtype="Float64")
    _, m_bool = embed_anndata(ad_bool, embedding_key=None, device="cpu", random_state=0)
    assert m_bool.abstained_ is True
    assert m_bool.count_mode_ == "inverted_obs_total"
    assert ad_bool.uns["rheon"]["counts_source"] == "X+obs['n_counts']"

    # 4. Object-dtype time_key with pd.NA unlabeled cells converts cleanly to NaN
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


def test_noncompressed_sparse_inputs_and_non_numeric_depth_guards():
    """Non-compressed sparse matrices match CSR parity; non-numeric counts/complex obs degrade cleanly."""
    import warnings
    import scipy.sparse as sp
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    from rheon import score_switch_genes
    from rheon.drivers import resolve_counts_matrix, shannon_transcriptional_entropy

    rng = np.random.default_rng(77)
    s, _, X_pca = _make_trajectory_pca()
    n_cells = X_pca.shape[0]
    X_dense = np.abs(X_pca).astype(np.float32)
    V_dense = np.zeros_like(X_dense)
    V_dense[:, 0] = 0.2
    C_dense = rng.poisson(3.0, size=(n_cells, 12)).astype(np.int32)
    C_dense[:, 0] += 2

    X_csr = sp.csr_matrix(X_dense)
    V_csr = sp.csr_matrix(V_dense)
    C_csr = sp.csr_matrix(C_dense)
    m_ref = Rheon(device="cpu", random_state=0).fit(X_csr, velocity_prior=V_csr, counts=C_csr)
    tr_ref = m_ref.transform(X_csr)
    ent_ref = shannon_transcriptional_entropy(C_csr, chunk_size=24)
    lm = m_ref.sub_["argmax_lm"]
    fp = np.column_stack([np.linspace(0.0, 1.0, len(m_ref.phi_lm_)), np.linspace(1.0, 0.0, len(m_ref.phi_lm_))])
    sw_ref = score_switch_genes(C_csr, lm, m_ref.phi_lm_, fp)

    for sp_cls in (sp.coo_matrix, sp.lil_matrix, sp.dok_matrix, sp.dia_matrix, sp.bsr_matrix):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
            X_sp, V_sp, C_sp = sp_cls(X_dense), sp_cls(V_dense), sp_cls(C_dense)
        m_sp = Rheon(device="cpu", random_state=0).fit(X_sp, velocity_prior=V_sp, counts=C_sp)
        assert np.allclose(m_sp.pseudotime_, m_ref.pseudotime_, equal_nan=True)
        tr_sp = m_sp.transform(X_sp)
        assert np.allclose(tr_sp["pseudotime"], tr_ref["pseudotime"], equal_nan=True)
        assert np.allclose(shannon_transcriptional_entropy(C_sp, chunk_size=24), ent_ref)
        assert np.allclose(score_switch_genes(C_sp, lm, m_ref.phi_lm_, fp), sw_ref)

    complex_warn = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
    for bad_counts, expected_substr in (
        (np.full((n_cells, 8), "abc", dtype="U4"), "non-numeric dtype"),
        (np.full((n_cells, 8), b"abc", dtype="S4"), "non-numeric dtype"),
        (np.full((n_cells, 8), "abc", dtype=object), "non-numeric values"),
        (np.full((n_cells, 8), np.complex128(2.0 + 1j), dtype=object), "complex values"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = resolve_counts_matrix(bad_counts)
        assert res.mode == "unrecoverable" and not res.is_usable
        assert not any(issubclass(w.category, complex_warn) for w in caught)
        assert any(issubclass(w.category, UserWarning) and expected_substr in str(w.message) for w in caught)

    totals = C_dense.sum(axis=1).astype(np.float64)
    X_nl = np.log1p(1e4 * C_dense.astype(np.float64) / totals[:, None]).astype(np.float32)
    for bad_obs in (
        np.asarray(totals + 1.0j, dtype=np.complex128),
        pd.Categorical(np.asarray(totals + 1.0j, dtype=np.complex128)),
    ):
        ad_cplx = anndata.AnnData(X=X_nl.copy())
        ad_cplx.obsm["X_pca"] = X_pca.copy()
        ad_cplx.obs["total_counts"] = bad_obs
        ad_cplx.obs["n_counts"] = totals
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, m_c = embed_anndata(ad_cplx, embedding_key=None, device="cpu", random_state=0)
        assert not any(issubclass(w.category, complex_warn) for w in caught)
        assert ad_cplx.uns["rheon"]["counts_source"] == "X+obs['n_counts']"
        assert m_c.count_mode_ == "inverted_obs_total"

    ad_str = anndata.AnnData(X=X_nl.copy(), layers={"counts": np.full((n_cells, 12), "abc", dtype="U4")})
    ad_str.obsm["X_pca"] = X_pca.copy()
    assert ad_str.layers["counts"].dtype.kind == "U"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, m_str = embed_anndata(ad_str, embedding_key=None, device="cpu", random_state=0)
    assert m_str.count_mode_ == "unrecoverable"
    assert any(issubclass(w.category, UserWarning) and "non-numeric dtype" in str(w.message) for w in caught)
