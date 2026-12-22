"""Regression tests for v0.9.6: multi-group row-order permutation invariance and v0.9.5 quick fixes."""
from __future__ import annotations

import numpy as np
import pytest

from rheon import Rheon, embed_anndata
from rheon.geometry import gavish_donoho_denoise


def _assert_perm_invariant(m0: Rheon, m1: Rheon, perm: np.ndarray, atol: float = 1e-12) -> None:
    """Assert exact structural & <= atol numerical invariance between fit(X) and fit(X[perm])."""
    assert m0.abstained_ == m1.abstained_
    assert m0.n_cycles_ == m1.n_cycles_
    assert m0.n_fates_ == m1.n_fates_
    assert len(m0.components_) == len(m1.components_)
    assert [c["cid"] for c in m0.components_] == [c["cid"] for c in m1.components_]
    assert [c["regime"] for c in m0.components_] == [c["regime"] for c in m1.components_]
    assert [c["static_exit"] for c in m0.components_] == [c["static_exit"] for c in m1.components_]

    np.testing.assert_array_equal(m0.is_static_[perm], m1.is_static_)
    np.testing.assert_array_equal(m0.comp_lm_, m1.comp_lm_)
    np.testing.assert_array_equal(m0.sub_["comp_cell"][perm], m1.sub_["comp_cell"])
    np.testing.assert_array_equal(m0.branch_labels_[perm], m1.branch_labels_)
    np.testing.assert_array_equal(m0.sub_["lm_idx"], perm[m1.sub_["lm_idx"]])
    np.testing.assert_array_equal(m0.roots_, perm[m1.roots_])
    np.testing.assert_array_equal(m0.terminals_, perm[m1.terminals_])

    np.testing.assert_allclose(m0.pseudotime_[perm], m1.pseudotime_, rtol=0.0, atol=atol, equal_nan=True)
    if m0.root_distance_ is not None:
        assert m1.root_distance_ is not None
        np.testing.assert_allclose(m0.root_distance_[perm], m1.root_distance_, rtol=0.0, atol=atol, equal_nan=True)
    np.testing.assert_allclose(m0.cyclic_phase_[perm], m1.cyclic_phase_, rtol=0.0, atol=atol, equal_nan=True)
    assert m0.fate_probs_.shape == m1.fate_probs_.shape
    if m0.fate_probs_.size > 0:
        np.testing.assert_allclose(m0.fate_probs_[perm], m1.fate_probs_, rtol=0.0, atol=atol, equal_nan=True)
    np.testing.assert_allclose(m0.velocity_[perm], m1.velocity_, rtol=0.0, atol=atol, equal_nan=True)
    np.testing.assert_allclose(m0.growth_rate_[perm], m1.growth_rate_, rtol=0.0, atol=max(atol, 1e-10), equal_nan=True)


def _make_multigroup_datasets():
    rng = np.random.default_rng(2026)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 4)))
    t1 = np.linspace(0.0, 1.0, 240)
    t2 = np.linspace(0.0, 1.0, 220)

    # 1. Active trajectory + static Gaussian (2 components)
    X_a1 = np.column_stack([3.0 * t1, 0.8 * np.sin(np.pi * t1)]) @ Q[:, :2].T + rng.normal(0.0, 0.04, (240, 20))
    X_a2 = rng.normal(0.0, 0.25, (200, 20)) + 18.0 * Q[:, 2]
    X_act_stat = np.vstack([X_a1, X_a2])
    t_act_stat = np.concatenate([np.floor(t1 * 4.0), rng.choice([0.0, 1.0, 2.0, 3.0], size=200)])

    # 2. Two active trajectories (2 components, unequal & equal sizes)
    X_b2 = np.column_stack([2.6 * t2, 0.7 * np.cos(np.pi * t2)]) @ Q[:, 2:4].T + 18.0 * Q[:, 0] + rng.normal(0.0, 0.04, (220, 20))
    X_two_act = np.vstack([X_a1, X_b2])
    t_two_act = np.concatenate([np.floor(t1 * 4.0), np.floor(t2 * 4.0)])
    t_stagger = np.concatenate([np.floor(t1 * 3.0), 2.0 + np.floor(t2 * 3.0)])

    X_b2_eq = np.column_stack([2.6 * t1, 0.7 * np.cos(np.pi * t1)]) @ Q[:, 2:4].T + 18.0 * Q[:, 0] + rng.normal(0.0, 0.04, (240, 20))
    X_two_eq = np.vstack([X_a1, X_b2_eq])

    # 3. Three components: active + pure cycle + static Gaussian
    ang = rng.uniform(0.0, 2.0 * np.pi, 300)
    X_cyc = np.column_stack([1.5 * np.cos(ang), 1.5 * np.sin(ang)]) @ Q[:, 2:4].T + 18.0 * Q[:, 0] + rng.normal(0.0, 0.04, (300, 20))
    X_stat3 = rng.normal(0.0, 0.25, (200, 20)) - 18.0 * Q[:, 1]
    X_three = np.vstack([X_a1, X_cyc, X_stat3])

    # 4. Small-N <= 256 two active trajectories
    ts1 = np.linspace(0.0, 1.0, 120)
    ts2 = np.linspace(0.0, 1.0, 100)
    Q10, _ = np.linalg.qr(rng.standard_normal((10, 4)))
    X_s1 = np.column_stack([3.0 * ts1, 0.6 * np.sin(np.pi * ts1)]) @ Q10[:, :2].T + rng.normal(0.0, 0.04, (120, 10))
    X_s2 = np.column_stack([2.5 * ts2, 0.5 * np.cos(np.pi * ts2)]) @ Q10[:, 2:4].T + 15.0 * Q10[:, 0] + rng.normal(0.0, 0.04, (100, 10))
    X_small2 = np.vstack([X_s1, X_s2])
    t_small2 = np.concatenate([np.floor(ts1 * 3.0), np.floor(ts2 * 3.0)])

    return {
        "act_stat": (X_act_stat, t_act_stat, 2),
        "two_act": (X_two_act, t_two_act, 2),
        "two_act_stagger": (X_two_act, t_stagger, 2),
        "two_eq": (X_two_eq, None, 2),
        "three_mix": (X_three, None, 3),
        "small_n_2": (X_small2, t_small2, 2),
    }


def test_multigroup_row_permutation_invariance_without_time():
    """Multi-component fits without time_labels must be row-permutation invariant across topology, seeds, and fields."""
    datasets = _make_multigroup_datasets()
    for name in ("act_stat", "two_act", "two_eq", "three_mix", "small_n_2"):
        X, _, exp_comps = datasets[name]
        m0 = Rheon(device="cpu", random_state=0).fit(X)
        assert len(m0.components_) == exp_comps
        for sd in range(4):
            perm = np.random.default_rng(1100 + sd).permutation(len(X))
            m1 = Rheon(device="cpu", random_state=0).fit(X[perm])
            _assert_perm_invariant(m0, m1, perm, atol=1e-12)


def test_multigroup_row_permutation_invariance_with_time():
    """Multi-component fits with time_labels (synchronized, staggered, and small-N) must be row-permutation invariant."""
    datasets = _make_multigroup_datasets()
    for name in ("act_stat", "two_act", "two_act_stagger", "small_n_2"):
        X, tl, exp_comps = datasets[name]
        assert tl is not None
        m0 = Rheon(device="cpu", random_state=0).fit(X, time_labels=tl)
        assert len(m0.components_) == exp_comps
        for sd in range(4):
            perm = np.random.default_rng(2200 + sd).permutation(len(X))
            m1 = Rheon(device="cpu", random_state=0).fit(X[perm], time_labels=tl[perm])
            _assert_perm_invariant(m0, m1, perm, atol=1e-12)


def test_multigroup_row_permutation_invariance_with_root_and_priors():
    """Multi-component fits with int root, boolean-mask root, potency_prior, and velocity_prior stay permutation invariant."""
    rng = np.random.default_rng(808)
    Q, _ = np.linalg.qr(rng.standard_normal((16, 4)))
    t1 = np.linspace(0.0, 1.0, 180)
    t2 = np.linspace(0.0, 1.0, 160)
    X1 = np.column_stack([3.0 * t1, 0.7 * np.sin(np.pi * t1)]) @ Q[:, :2].T + rng.normal(0.0, 0.04, (180, 16))
    X2 = np.column_stack([2.6 * t2, 0.6 * np.cos(np.pi * t2)]) @ Q[:, 2:4].T + 18.0 * Q[:, 0] + rng.normal(0.0, 0.04, (160, 16))
    X = np.vstack([X1, X2])

    rmask = np.zeros(len(X), dtype=bool)
    rmask[:4] = True
    rmask[180:184] = True
    pot = np.concatenate([1.0 - t1, 1.0 - t2]) + rng.normal(0.0, 0.04, len(X))
    V1 = np.column_stack([np.full_like(t1, 3.0), 0.7 * np.pi * np.cos(np.pi * t1)]) @ Q[:, :2].T
    V2 = np.column_stack([np.full_like(t2, 2.6), -0.6 * np.pi * np.sin(np.pi * t2)]) @ Q[:, 2:4].T
    V = np.vstack([V1, V2])

    cases = [
        ("int_root", lambda p: {"root": int(np.where(p == 0)[0][0])}),
        ("mask_root", lambda p: {"root": rmask[p]}),
        ("potency", lambda p: {"potency_prior": pot[p]}),
        ("velocity", lambda p: {"velocity_prior": V[p]}),
    ]
    ident = np.arange(len(X))
    for _, kw_fn in cases:
        m0 = Rheon(device="cpu", random_state=0).fit(X, **kw_fn(ident))
        assert len(m0.components_) == 2
        for sd in range(3):
            perm = np.random.default_rng(3300 + sd).permutation(len(X))
            m1 = Rheon(device="cpu", random_state=0).fit(X[perm], **kw_fn(perm))
            _assert_perm_invariant(m0, m1, perm, atol=1e-12)


def test_counts_source_none_string_h5ad_lossless(tmp_path):
    """embed_anndata stores counts_source='none' (never None) so h5ad round-trips losslessly across anndata 0.10+."""
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(19)
    X_gauss = rng.standard_normal((120, 12))
    ad = anndata.AnnData(X=np.abs(X_gauss).astype(np.float32))
    ad.obsm["X_pca"] = X_gauss
    ad, _ = embed_anndata(ad, use_rep="X_pca", embedding_key=None, device="cpu", random_state=0)
    assert ad.uns["rheon"]["counts_source"] == "none"
    p = tmp_path / "no_counts.h5ad"
    ad.write_h5ad(p)
    ad_rt = anndata.read_h5ad(p)
    assert "counts_source" in ad_rt.uns["rheon"]
    assert ad_rt.uns["rheon"]["counts_source"] == "none"


def test_mp_isotropic_noise_unreachable_and_six_exits_only():
    """Isotropic Gaussian noise (r_mp == 0) retains r_gd >= 1 and exits via gaussian_null_bic, never mp_isotropic_noise."""
    rng = np.random.default_rng(31)
    X_iso = rng.standard_normal((300, 50))
    gd = gavish_donoho_denoise(X_iso, device="cpu")
    assert gd["r_mp"] == 0
    assert gd["r_gd"] >= 1
    m_iso = Rheon(device="cpu", random_state=0).fit(X_iso)
    assert m_iso.abstained_ is True
    assert m_iso.components_[0]["static_exit"] == "gaussian_null_bic"

    X_const = np.ones((40, 8), dtype=np.float64)
    m_const = Rheon(device="cpu", random_state=0).fit(X_const, root=0)
    assert m_const.abstained_ is True
    assert m_const.components_[0]["static_exit"] == "zero_diameter"
    assert m_const.root_distance_ is not None
    np.testing.assert_allclose(m_const.root_distance_, 0.0, atol=0.0)
