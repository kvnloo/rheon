"""Unit tests verifying rank_branch and static_exit diagnostics and shared cleanup invariants."""
from __future__ import annotations

import numpy as np
import pytest

from rheon import Rheon, embed_anndata
from rheon import geometry as geom
from rheon import model as rmod
from rheon import tpt as rtpt
from rheon import transport as rtr


def test_rank_branch_and_static_exit_core_diagnostics():
    """Verify rank_branch and static_exit populate accurately across active, static, and degenerate paths."""
    assert geom._DENSE_EIGH_MAX == 400
    assert rmod._DENSE_EIGH_MAX == geom._DENSE_EIGH_MAX
    assert rtr._DENSE_EIGH_MAX == geom._DENSE_EIGH_MAX
    assert rtpt._DENSE_EIGH_MAX == geom._DENSE_EIGH_MAX
    assert not hasattr(rmod, "_hodge_harmonic_vs_gradient")
    assert not hasattr(geom, "nystrom_stream_lift")

    rng = np.random.default_rng(42)

    # 1a. Low-rank signal in white-noise bulk -> untruncated_mp_tw1
    t = np.linspace(0.0, 1.0, 240)
    Q, _ = np.linalg.qr(rng.standard_normal((25, 2)))
    X_arc = np.column_stack([np.cos(np.pi * t), np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (240, 25))
    gd_arc = geom.gavish_donoho_denoise(X_arc, device="cpu")
    assert gd_arc["rank_branch"] in {"untruncated_mp_tw1", "truncated_mp"}
    assert gd_arc["r_gd"] == 2

    # 1b. High signal fraction (> D/2) with clean MP bulk tail -> untruncated_mp_tw1
    Q_hi, _ = np.linalg.qr(rng.standard_normal((16, 10)))
    X_kn = (rng.standard_normal((1200, 10)) * np.linspace(12.0, 4.0, 10)) @ Q_hi.T + rng.normal(0.0, 0.5, (1200, 16))
    gd_kn = geom.gavish_donoho_denoise(X_kn, device="cpu")
    assert gd_kn["rank_branch"] == "untruncated_mp_tw1"
    assert gd_kn["r_gd"] == 10

    # 1c. Top-50 PCs of a wider (n=150, G=2000) matrix -> truncated_mp
    X_wide = rng.standard_normal((150, 2000))
    X_wide += np.outer(np.linspace(-3.0, 3.0, 150), rng.standard_normal(2000) * 0.25)
    U_w, sv_w, _ = np.linalg.svd(X_wide - X_wide.mean(axis=0, keepdims=True), full_matrices=False)
    gd_trunc = geom.gavish_donoho_denoise(U_w[:, :50] * sv_w[:50], max_rows=150, device="cpu")
    assert gd_trunc["rank_branch"] == "truncated_mp"

    # 1d. Constant matrix -> degenerate_zero
    gd_zero = geom.gavish_donoho_denoise(np.ones((40, 10)), device="cpu")
    assert gd_zero["rank_branch"] == "degenerate_zero"

    # 2. Active trajectory: Rheon summary & components
    m_act = Rheon(device="cpu", random_state=0).fit(X_arc)
    assert not m_act.abstained_
    assert m_act.rank_branch_ == gd_arc["rank_branch"]
    assert m_act.components_[0]["static_exit"] == "none"
    assert m_act.summary()["rank_branch"] == gd_arc["rank_branch"]
    assert m_act.summary()["static_exit"] == ["none"]

    # 3. Locally isotropic disk null -> locally_isotropic_null
    ang = rng.uniform(0.0, 2.0 * np.pi, 350)
    rad = np.sqrt(rng.uniform(0.0, 1.0, 350))
    X_disk = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]) @ Q.T + rng.normal(0.0, 0.02, (350, 25))
    st_disk = geom.test_component_static_null(X_disk, {"M_c": 100, "force_mp_static": False}, seed=0)
    assert st_disk["is_static"] is True
    assert st_disk["static_exit"] == "locally_isotropic_null"
    assert st_disk["rank_branch"] in {"untruncated_mp_tw1", "truncated_mp", "pass1_tw1_fallback", "pass1_unconverged", "pass1"}

    # 4. Degenerate-size, zero-diameter, and empty-latent exits
    st_deg = geom.test_component_static_null(X_arc[:3], {"M_c": 2, "force_mp_static": False}, seed=0)
    assert st_deg["is_static"] is True and st_deg["static_exit"] == "degenerate_size"

    m_const = Rheon(device="cpu", random_state=0).fit(np.ones((40, 8), dtype=np.float64))
    assert m_const.abstained_ is True
    assert m_const.rank_branch_ == "degenerate_zero"
    assert m_const.components_[0]["static_exit"] == "zero_diameter"

    m_empty = Rheon(device="cpu", random_state=0).fit(np.zeros((20, 0), dtype=np.float64))
    assert m_empty.abstained_ is True
    assert m_empty.rank_branch_ == "empty_latent"
    assert m_empty.components_[0]["static_exit"] == "empty_latent"
    assert m_empty.summary()["rank_branch"] == "empty_latent"
    assert m_empty.summary()["static_exit"] == ["empty_latent"]


def test_rank_branch_and_static_exit_anndata_uns():
    """Verify rank_branch and static_exit are stored in adata.uns['rheon'] for active and static inputs."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(42)

    t = np.linspace(0.0, 1.0, 240)
    Q, _ = np.linalg.qr(rng.standard_normal((25, 2)))
    X_arc = np.column_stack([np.cos(np.pi * t), np.sin(np.pi * t)]) @ Q.T + rng.normal(0.0, 0.04, (240, 25))
    ad_act = ad.AnnData(X=np.abs(X_arc).astype(np.float32))
    ad_act.obsm["X_pca"] = X_arc.astype(np.float64)
    _, m_act = embed_anndata(ad_act, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert not m_act.abstained_
    assert ad_act.uns["rheon"]["rank_branch"] == m_act.rank_branch_
    assert ad_act.uns["rheon"]["static_exit"] == ["none"]

    X_gauss = rng.standard_normal((300, 20))
    ad_st = ad.AnnData(X=np.abs(X_gauss).astype(np.float32))
    ad_st.obsm["X_pca"] = X_gauss.astype(np.float64)
    _, m_st = embed_anndata(ad_st, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert m_st.abstained_ is True
    assert m_st.components_[0]["static_exit"] == "gaussian_null_bic"
    assert ad_st.uns["rheon"]["static_exit"] == ["gaussian_null_bic"]
    assert ad_st.uns["rheon"]["rank_branch"] == m_st.rank_branch_
