"""Regression tests for HDF5/h5ad round-trip after embed_anndata and v0.9.5 sparse/diagnostic polishes."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon, embed_anndata
from rheon.drivers import _DeclaredTotalCounts, _iter_count_chunks, shannon_transcriptional_entropy


def _assert_uns_rheon_roundtrip(ad_orig, ad_rt, model):
    """Assert zero-loss round-trip of adata.uns['rheon'], obs, and obsm against both in-memory adata and model.summary()."""
    # 1. model.summary() contract stays completely unchanged (components is still list[dict])
    ms = model.summary()
    assert isinstance(ms["components"], list)
    assert all(isinstance(c, dict) for c in ms["components"])

    # 2. obs columns round-trip bit-identically (including NaNs)
    obs_cols = [
        "rheon_pseudotime",
        "rheon_cyclic_phase",
        "rheon_fate_entropy",
        "rheon_growth_rate",
        "rheon_branch",
        "rheon_is_static",
    ]
    if "rheon_root_distance" in ad_orig.obs:
        obs_cols.append("rheon_root_distance")
    for col in obs_cols:
        assert col in ad_rt.obs, f"Missing obs column {col}"
        v0 = ad_orig.obs[col].to_numpy()
        v1 = ad_rt.obs[col].to_numpy()
        if np.issubdtype(v0.dtype, np.floating):
            np.testing.assert_allclose(v1, v0, rtol=0.0, atol=0.0, equal_nan=True)
        else:
            np.testing.assert_array_equal(v1, v0)

    # 3. obsm arrays round-trip with exact shapes and values (including 0-column arrays)
    for key in ("rheon_fate_probs", "rheon_velocity", "rheon_velocity_umap"):
        if key in ad_orig.obsm:
            assert key in ad_rt.obsm, f"Missing obsm key {key}"
            assert ad_rt.obsm[key].shape == ad_orig.obsm[key].shape
            np.testing.assert_allclose(ad_rt.obsm[key], ad_orig.obsm[key], rtol=0.0, atol=0.0, equal_nan=True)

    # 4. uns['rheon'] keys round-trip with zero data loss
    u0 = ad_orig.uns["rheon"]
    u1 = ad_rt.uns["rheon"]
    assert set(u1.keys()) == set(u0.keys())
    assert str(u1["rank_branch"]) == str(u0["rank_branch"]) == str(ms["rank_branch"])
    assert list(u1["static_exit"]) == list(u0["static_exit"]) == list(ms["static_exit"])
    assert str(u1["count_mode"]) == str(u0["count_mode"]) == str(ms["count_mode"])
    assert u1["counts_source"] == u0["counts_source"]
    for arr_k in ("roots", "terminals", "branchpoints"):
        np.testing.assert_array_equal(np.asarray(u1[arr_k]), np.asarray(u0[arr_k]))
    assert dict(u1["branch_graph"]) == dict(u0["branch_graph"])

    # 5. summary dict & component-keyed dict round-trip with zero loss against model.summary()
    s1 = u1["summary"]
    assert set(s1.keys()) == set(ms.keys())
    for k in ("n_cells", "n_landmarks", "n_components", "n_cycles", "n_roots", "n_terminals", "n_fates"):
        assert int(s1[k]) == int(ms[k])
    for k in ("abstained", "orientation_identifiable"):
        assert bool(s1[k]) is bool(ms[k])
    np.testing.assert_allclose(float(s1["static_fraction"]), float(ms["static_fraction"]), rtol=0.0, atol=0.0)
    assert str(s1["count_mode"]) == str(ms["count_mode"])
    assert str(s1["rank_branch"]) == str(ms["rank_branch"])
    assert list(s1["static_exit"]) == list(ms["static_exit"])
    assert {k: bool(v) for k, v in s1["converged"].items()} == {k: bool(v) for k, v in ms["converged"].items()}

    comps_rt = s1["components"]
    assert isinstance(comps_rt, dict)
    assert sorted(comps_rt.keys(), key=int) == [str(i) for i in range(len(ms["components"]))]
    for i, c_ref in enumerate(ms["components"]):
        c_rt = comps_rt[str(i)]
        assert set(c_rt.keys()) == set(c_ref.keys())
        for ck, cv in c_ref.items():
            rv = c_rt[ck]
            if isinstance(cv, bool):
                assert bool(rv) is cv
            elif isinstance(cv, (int, np.integer)):
                assert int(rv) == int(cv)
            elif isinstance(cv, (float, np.floating)):
                np.testing.assert_allclose(float(rv), float(cv), rtol=0.0, atol=0.0, equal_nan=True)
            else:
                assert str(rv) == str(cv)


def test_embed_anndata_h5ad_roundtrip_all_regimes(tmp_path):
    """embed_anndata -> write_h5ad -> read_h5ad round-trips cleanly across active, mixed, abstained, cyclic, timecourse, and degenerate regimes."""
    anndata = pytest.importorskip("anndata")
    h5py = pytest.importorskip("h5py")

    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 1.0, 240)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X_arc = np.column_stack([np.cos(np.pi * t), np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (240, 20))

    # (a1) Single-component active rooted trajectory with UMAP projection
    ad_act = anndata.AnnData(X=np.abs(X_arc).astype(np.float32))
    ad_act.obsm["X_pca"] = X_arc.astype(np.float64)
    ad_act.obsm["X_umap"] = np.column_stack([t, np.sin(np.pi * t)])
    ad_act, m_act = embed_anndata(ad_act, use_rep="X_pca", embedding_key="X_umap", root=0, device="cpu", random_state=0)
    assert not m_act.abstained_
    assert len(m_act.components_) == 1

    # (a2) Time-course active trajectory with declared counts layer
    ad_tc = anndata.AnnData(X=np.abs(X_arc).astype(np.float32))
    ad_tc.obsm["X_pca"] = X_arc.astype(np.float64)
    ad_tc.obs["time"] = np.floor(t * 4.0).astype(np.float64)
    ad_tc.layers["counts"] = sp.csr_matrix(rng.poisson(5.0, size=(240, 20)).astype(np.int32))
    ad_tc, m_tc = embed_anndata(ad_tc, use_rep="X_pca", time_key="time", embedding_key=None, device="cpu", random_state=0)
    assert not m_tc.abstained_
    assert ad_tc.uns["rheon"]["counts_source"] == "layers['counts']"

    # (b) Multi-component mixture (active trajectory + separated static Gaussian cluster)
    X_static = rng.normal(0.0, 0.25, (200, 20)) + 20.0
    X_mix = np.vstack([X_arc, X_static])
    ad_mix = anndata.AnnData(X=np.abs(X_mix).astype(np.float32))
    ad_mix.obsm["X_pca"] = X_mix.astype(np.float64)
    ad_mix, m_mix = embed_anndata(ad_mix, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert not m_mix.abstained_
    assert len(m_mix.components_) == 2
    assert any(not c["is_static"] for c in m_mix.components_)
    assert any(c["is_static"] for c in m_mix.components_)

    # (c) Abstained Gaussian null (plus zero-diameter and empty-latent edge cases)
    X_gauss = rng.standard_normal((300, 20))
    ad_null = anndata.AnnData(X=np.abs(X_gauss).astype(np.float32))
    ad_null.obsm["X_pca"] = X_gauss.astype(np.float64)
    ad_null, m_null = embed_anndata(ad_null, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert m_null.abstained_ is True
    assert ad_null.obsm["rheon_fate_probs"].shape == (300, 0)
    assert ad_null.uns["rheon"]["counts_source"] == "none"

    ad_zero = anndata.AnnData(X=np.ones((40, 8), dtype=np.float32))
    ad_zero.obsm["X_pca"] = np.ones((40, 8), dtype=np.float64)
    ad_zero, m_zero = embed_anndata(ad_zero, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert m_zero.abstained_ is True

    ad_empty = anndata.AnnData(X=np.ones((20, 4), dtype=np.float32))
    ad_empty.obsm["X_pca"] = np.zeros((20, 0), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ad_empty, m_empty = embed_anndata(ad_empty, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert m_empty.abstained_ is True

    # (d) Cyclic trajectory (pure ring)
    ang = rng.uniform(0.0, 2.0 * np.pi, 400)
    X_cyc = np.column_stack([np.cos(ang), np.sin(ang)]) @ Q.T + rng.normal(0.0, 0.05, (400, 20))
    ad_cyc = anndata.AnnData(X=np.abs(X_cyc).astype(np.float32))
    ad_cyc.obsm["X_pca"] = X_cyc.astype(np.float64)
    ad_cyc, m_cyc = embed_anndata(ad_cyc, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert not m_cyc.abstained_
    assert m_cyc.n_cycles_ >= 1
    assert m_cyc.components_[0]["regime"] == "pure_cycle"

    cases = [
        ("active_rooted", ad_act, m_act),
        ("timecourse_counts", ad_tc, m_tc),
        ("multi_comp_active_static", ad_mix, m_mix),
        ("abstained_gaussian", ad_null, m_null),
        ("zero_diameter", ad_zero, m_zero),
        ("empty_latent", ad_empty, m_empty),
        ("cyclic_ring", ad_cyc, m_cyc),
    ]
    for name, adata_i, model_i in cases:
        p = tmp_path / f"{name}.h5ad"
        adata_i.write_h5ad(p)
        with h5py.File(p, "r") as hf:
            assert "uns/rheon/summary/components" in hf
            assert sorted(hf["uns/rheon/summary/components"].keys(), key=int) == [
                str(i) for i in range(len(model_i.components_))
            ]
        ad_rt = anndata.read_h5ad(p)
        _assert_uns_rheon_roundtrip(adata_i, ad_rt, model_i)


def test_fit_sparse_counts_single_tocsr_and_canonical_csr_zero_copy():
    """Non-row-sliceable sparse counts (COO/DIA/BSR) convert via .tocsr() at most once per fit(); canonical CSR stays zero-copy."""
    class SpyCOO(sp.coo_matrix):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tocsr_calls = 0

        def tocsr(self, copy=False):
            self.tocsr_calls += 1
            return super().tocsr(copy=copy)

    class SpyCOOArray(sp.coo_array):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tocsr_calls = 0

        def tocsr(self, copy=False):
            self.tocsr_calls += 1
            return super().tocsr(copy=copy)

    class SpyDIA(sp.dia_matrix):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tocsr_calls = 0

        def tocsr(self, copy=False):
            self.tocsr_calls += 1
            return super().tocsr(copy=copy)

    class SpyBSR(sp.bsr_matrix):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tocsr_calls = 0

        def tocsr(self, copy=False):
            self.tocsr_calls += 1
            return super().tocsr(copy=copy)

    class SpyCSR(sp.csr_matrix):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tocsr_calls = 0

        def tocsr(self, copy=False):
            self.tocsr_calls += 1
            return super().tocsr(copy=copy)

    rng = np.random.default_rng(17)
    N = 280
    t = np.linspace(0.0, 1.0, N)
    X = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) + rng.normal(0.0, 0.05, (N, 2))
    lam = np.outer(np.linspace(1.0, 4.0, N), np.linspace(0.5, 2.5, 20))
    C_int = rng.poisson(lam).astype(np.int32)
    C_log = np.log1p(C_int.astype(np.float64))

    # Canonical CSR: zero .tocsr() calls and zero-copy chunk views
    c_csr = SpyCSR(C_int)
    c_csr.sum_duplicates()
    assert c_csr.has_canonical_format
    m_csr = Rheon(device="cpu", random_state=0).fit(X, counts=c_csr)
    assert c_csr.tocsr_calls == 0
    for is_sp, _, _, _, _, data_c in _iter_count_chunks(c_csr, chunk_size=64):
        assert is_sp is True
        if data_c.size > 0:
            assert np.shares_memory(data_c, c_csr.data)

    # Raw-int COO matrix, COO array, and BSR matrix: <= 1 .tocsr() call and bit-identical fit
    for label, spy in [
        ("coo_matrix", SpyCOO(C_int)),
        ("coo_array", SpyCOOArray(C_int)),
        ("bsr_matrix", SpyBSR(C_int)),
    ]:
        m_alt = Rheon(device="cpu", random_state=0).fit(X, counts=spy)
        assert spy.tocsr_calls == 1, f"{label}: expected 1 tocsr() call, got {spy.tocsr_calls}"
        assert m_alt.abstained_ == m_csr.abstained_
        assert m_alt.count_mode_ == m_csr.count_mode_ == "raw_int"
        np.testing.assert_allclose(m_alt.pseudotime_, m_csr.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)

    # DIA matrix: <= 1 .tocsr() call and exact parity with CSR
    C_dia_raw = sp.diags(
        [np.full(20, 2, dtype=np.int32), np.full(19, 3, dtype=np.int32)],
        [0, 1],
        shape=(N, 20),
        format="dia",
        dtype=np.int32,
    )
    spy_dia = SpyDIA(C_dia_raw)
    m_dia = Rheon(device="cpu", random_state=0).fit(X, counts=spy_dia)
    m_dia_csr = Rheon(device="cpu", random_state=0).fit(X, counts=C_dia_raw.tocsr())
    assert spy_dia.tocsr_calls == 1
    assert m_dia.abstained_ == m_dia_csr.abstained_
    np.testing.assert_allclose(m_dia.pseudotime_, m_dia_csr.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)

    # log1p COO and _DeclaredTotalCounts wrapping COO: <= 1 .tocsr() call each
    spy_log = SpyCOO(C_log)
    m_log = Rheon(device="cpu", random_state=0).fit(X, counts=spy_log)
    assert spy_log.tocsr_calls == 1
    assert m_log.count_mode_ == "inverted_log1p"
    np.testing.assert_allclose(m_log.pseudotime_, m_csr.pseudotime_, rtol=0.0, atol=1e-12, equal_nan=True)

    spy_decl_raw = SpyCOO(C_log)
    spy_decl = _DeclaredTotalCounts(spy_decl_raw, C_int.sum(axis=1))
    m_decl = Rheon(device="cpu", random_state=0).fit(X, counts=spy_decl)
    assert spy_decl_raw.tocsr_calls == 1
    assert m_decl.count_mode_ == "inverted_obs_total"

    # Multi-component fit with COO counts still converts only once
    Q20, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X_arc20 = np.column_stack([np.cos(np.pi * t), np.sin(np.pi * t)]) @ Q20.T + rng.normal(0.0, 0.04, (N, 20))
    X_mix = np.vstack([X_arc20, rng.normal(0.0, 0.25, (200, 20)) + 20.0])
    C_mix = rng.poisson(np.outer(np.linspace(1.0, 4.0, len(X_mix)), np.linspace(0.5, 2.5, 20))).astype(np.int32)
    spy_mix = SpyCOO(C_mix)
    m_mix = Rheon(device="cpu", random_state=0).fit(X_mix, counts=spy_mix)
    assert len(m_mix.components_) == 2
    assert spy_mix.tocsr_calls == 1

    # Direct shannon_transcriptional_entropy(COO) also converts at most once
    spy_ent = SpyCOO(C_int)
    ent_coo = shannon_transcriptional_entropy(spy_ent)
    ent_csr = shannon_transcriptional_entropy(c_csr)
    assert spy_ent.tocsr_calls == 1
    np.testing.assert_allclose(ent_coo, ent_csr, rtol=0.0, atol=1e-13)


def test_rank_branch_fallback_matches_geometry(monkeypatch):
    """Fallback rank_branch in Rheon.fit matches geometry.py ('pass1', never stale 'pass1_gd')."""
    import rheon.model as rmod

    orig_build = rmod.build_mesoscopic_substrate

    def _build_without_rank_branch(*args, **kwargs):
        sub = orig_build(*args, **kwargs)
        sub["gd"].pop("rank_branch", None)
        return sub

    monkeypatch.setattr(rmod, "build_mesoscopic_substrate", _build_without_rank_branch)
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 1.0, 120)
    X = np.column_stack([2.0 * t, 0.5 * np.sin(np.pi * t)]) + rng.normal(0.0, 0.04, (120, 2))
    m = Rheon(device="cpu", random_state=0).fit(X)
    assert m.rank_branch_ == "pass1"
