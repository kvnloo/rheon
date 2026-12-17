"""Regression tests for geometry.py static-null SVD reuse and r_mp/r_subspace semantics."""
from __future__ import annotations

import numpy as np
import pytest

import rheon.geometry as geom


def test_static_null_reuses_gd_basis_without_duplicate_svd(monkeypatch: pytest.MonkeyPatch):
    """test_component_static_null must reuse gd_c['V_r'] instead of recomputing full SVD."""
    rng = np.random.default_rng(21)

    orig_svd = np.linalg.svd
    svd_calls = []

    def _spy_svd(a, *args, **kwargs):
        svd_calls.append(a.shape)
        return orig_svd(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", _spy_svd)

    # Case 1: m >= n (N=300, D=30) -> gavish_donoho_denoise uses eigh, so 0 SVD calls needed
    X_tall = rng.standard_normal((300, 30))
    comp_tall = {"M_c": 64, "force_mp_static": False}
    res_tall = geom.test_component_static_null(X_tall, comp_tall, seed=0)
    assert res_tall["is_static"] is True
    assert len(svd_calls) == 0

    # Case 2: m < n (N=80, D=160) -> only 1 SVD inside gavish_donoho_denoise, not 2
    svd_calls.clear()
    X_wide = rng.standard_normal((80, 160))
    comp_wide = {"M_c": 64, "force_mp_static": False}
    res_wide = geom.test_component_static_null(X_wide, comp_wide, seed=0)
    assert res_wide["is_static"] is True
    assert len(svd_calls) == 1


def test_gavish_donoho_r_mp_vs_r_subspace_semantics():
    """gavish_donoho_denoise separates raw MP spike count (r_mp) from retained subspace rank."""
    rng = np.random.default_rng(22)

    # Isotropic bulk: 0 MP spikes, full nonzero support retained
    X_iso = rng.standard_normal((400, 20))
    res_iso = geom.gavish_donoho_denoise(X_iso, seed=0, device="cpu")
    assert res_iso["r_mp"] == 0
    assert res_iso["r_subspace"] == 20
    assert res_iso["r_gd"] == 20

    # Spiked rank-3 matrix: r_mp == r_subspace == r_gd == 3
    U = rng.standard_normal((400, 3))
    V = rng.standard_normal((3, 50))
    X_sp = 4.0 * (U @ V) + rng.standard_normal((400, 50))
    res_sp = geom.gavish_donoho_denoise(X_sp, seed=0, device="cpu")
    assert res_sp["r_mp"] == 3
    assert res_sp["r_subspace"] == 3
    assert res_sp["r_gd"] == 3

    # Constant matrix: all zero
    res_const = geom.gavish_donoho_denoise(np.ones((40, 10)), seed=0, device="cpu")
    assert res_const["r_mp"] == 0
    assert res_const["r_subspace"] == 0
    assert res_const["r_gd"] == 0


def test_static_null_parity_after_svd_reuse():
    """Reusing gd_c['V_r'] yields identical static-null decisions on ellipsoid, Gaussian, and structured data."""
    rng = np.random.default_rng(23)
    X_ell = rng.standard_normal((500, 30))
    X_ell[:, 0] *= 10.0
    res_ell = geom.test_component_static_null(X_ell, {"M_c": 80, "force_mp_static": False}, seed=0)
    assert res_ell["is_static"] is True
    assert res_ell["delta_bic"] <= 0.0

    # Structured 1D curve embedded in 30D must not abstain
    s = rng.uniform(0.0, 1.0, 500)
    Q, _ = np.linalg.qr(rng.standard_normal((30, 2)))
    X_curve = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s)]) @ Q.T + rng.normal(0.0, 0.04, (500, 30))
    res_curve = geom.test_component_static_null(X_curve, {"M_c": 80, "force_mp_static": False}, seed=0)
    assert res_curve["is_static"] is False
    assert res_curve["delta_bic"] > 0.0
