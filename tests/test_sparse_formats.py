"""Regression tests for sparse matrix format support across fit, transform, and embed_anndata."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from rheon import Rheon


def _make_curve_and_velocity(n: int = 120, d: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n)
    X = np.column_stack([3.5 * t, 0.9 * np.sin(np.pi * t), rng.normal(0.0, 0.08, (n, d - 2))])
    V = np.zeros_like(X)
    V[:, 0] = 3.5
    V[:, 1] = 0.9 * np.pi * np.cos(np.pi * t)
    return X, V


def _banded_dia(n: int, d: int, cls):
    mat = sp.diags([np.linspace(0.5, 3.5, d), np.full(d - 1, 0.25)], [0, 1], shape=(n, d), format="dia")
    return cls(mat)


@pytest.mark.parametrize(
    "ctor",
    [
        sp.coo_matrix, sp.coo_array,
        sp.lil_matrix, sp.lil_array,
        sp.dok_matrix, sp.dok_array,
        sp.bsr_matrix, sp.bsr_array,
    ],
)
def test_fit_and_transform_accept_all_sparse_formats(ctor):
    X, V = _make_curve_and_velocity()
    X_csr, V_csr = sp.csr_matrix(X), sp.csr_matrix(V)
    m_ref = Rheon(device="cpu", random_state=0).fit(X_csr, velocity_prior=V_csr)
    tr_ref = m_ref.transform(X_csr[:24])

    m_alt = Rheon(device="cpu", random_state=0).fit(ctor(X), velocity_prior=ctor(V))
    tr_alt = m_alt.transform(ctor(X[:24]))

    assert m_alt.orientation_identifiable_ == m_ref.orientation_identifiable_
    np.testing.assert_allclose(m_alt.pseudotime_, m_ref.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(m_alt.velocity_, m_ref.velocity_, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(tr_alt["pseudotime"], tr_ref["pseudotime"], rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(tr_alt["velocity"], tr_ref["velocity"], rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("dia_cls", [sp.dia_matrix, sp.dia_array])
def test_fit_and_transform_accept_dia_sparse_formats(dia_cls):
    X_dia, V_dia = _banded_dia(120, 6, dia_cls), _banded_dia(120, 6, dia_cls)
    X_csr, V_csr = X_dia.tocsr(), V_dia.tocsr()
    m_ref = Rheon(device="cpu", random_state=0).fit(X_csr, velocity_prior=V_csr)
    tr_ref = m_ref.transform(X_csr)

    m_alt = Rheon(device="cpu", random_state=0).fit(X_dia, velocity_prior=V_dia)
    tr_alt = m_alt.transform(X_dia)

    np.testing.assert_allclose(m_alt.pseudotime_, m_ref.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(tr_alt["pseudotime"], tr_ref["pseudotime"], rtol=0.0, atol=0.0, equal_nan=True)


def test_sparse_entry_single_tocsr_and_csr_zero_copy():
    class SpyCOO(sp.coo_matrix):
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

    X, V = _make_curve_and_velocity()
    x_csr, v_csr = SpyCSR(X), SpyCSR(V)
    m_csr = Rheon(device="cpu", random_state=0).fit(x_csr, velocity_prior=v_csr)
    m_csr.transform(x_csr)
    assert x_csr.tocsr_calls == 0 and v_csr.tocsr_calls == 0

    x_coo, v_coo, xn_coo = SpyCOO(X), SpyCOO(V), SpyCOO(X[:20])
    m_coo = Rheon(device="cpu", random_state=0).fit(x_coo, velocity_prior=v_coo)
    m_coo.transform(xn_coo)
    assert (x_coo.tocsr_calls, v_coo.tocsr_calls, xn_coo.tocsr_calls) == (1, 1, 1)
    np.testing.assert_allclose(m_coo.pseudotime_, m_csr.pseudotime_, rtol=0.0, atol=0.0, equal_nan=True)


def test_sparse_validation_rejects_nan_and_1d_cleanly():
    X, _ = _make_curve_and_velocity(n=40, d=4)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    for ctor in (sp.coo_matrix, sp.lil_matrix, sp.dok_matrix):
        with pytest.raises(ValueError, match="finite"):
            Rheon(device="cpu", random_state=0).fit(ctor(X_nan))
    with pytest.raises(ValueError, match="2D array X"):
        Rheon(device="cpu", random_state=0).fit(sp.coo_array(np.arange(10, dtype=np.float64)))


@pytest.mark.parametrize("v_ctor", [sp.csr_matrix, sp.csc_matrix, sp.csr_array, sp.csc_array])
def test_embed_anndata_accepts_sparse_velocity_obsm(v_ctor):
    anndata = pytest.importorskip("anndata")
    from rheon.anndata_io import embed_anndata

    X, V = _make_curve_and_velocity()
    ad_dense = anndata.AnnData(X=np.abs(X) + 1.0, obsm={"X_pca": X, "V_pca": V})
    ad_sparse = anndata.AnnData(X=np.abs(X) + 1.0, obsm={"X_pca": sp.csr_matrix(X), "V_pca": v_ctor(V)})
    _, m_dense = embed_anndata(ad_dense, use_rep="X_pca", velocity_key="V_pca", embedding_key=None)
    _, m_sparse = embed_anndata(ad_sparse, use_rep="X_pca", velocity_key="V_pca", embedding_key=None)

    assert m_sparse.orientation_identifiable_ == m_dense.orientation_identifiable_ is True
    np.testing.assert_allclose(m_sparse.pseudotime_, m_dense.pseudotime_, rtol=0.0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_sparse.velocity_, m_dense.velocity_, rtol=0.0, atol=1e-12, equal_nan=True)
