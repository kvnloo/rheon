"""Regression tests for repeated-eigenspace (m=59) permutation invariance and multi-chunk COO sparse handling."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import spearmanr

from rheon import Rheon
from rheon.drivers import (
    _aggregate_expr_to_landmarks,
    _iter_count_chunks,
    resolve_counts_matrix,
    shannon_transcriptional_entropy,
)


def _make_exact_orthonormal_centered(n_rows: int, n_cols: int, seed: int) -> np.ndarray:
    """Construct X of shape (n_rows, n_cols) with exact mean 0 and exact sample covariance X^T X / N = I."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_rows, n_cols))
    A -= A.mean(axis=0, keepdims=True)
    U, _, _ = np.linalg.svd(A, full_matrices=False)
    U -= U.mean(axis=0, keepdims=True)
    U2, _, _ = np.linalg.svd(U, full_matrices=False)
    return U2 * np.sqrt(float(n_rows))


def _build_traj_in_exact_bulk(signal: np.ndarray, noise_std: float, p: int = 60, seed: int = 314) -> np.ndarray:
    """Embed low-rank trajectory signal into an orthogonal exact-multiplicity isotropic noise bulk in R^p."""
    n_rows, k_sig = signal.shape
    sig = signal - signal.mean(axis=0, keepdims=True)
    basis = np.column_stack([np.ones(n_rows), sig])
    Q_b, _ = np.linalg.qr(basis)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_rows, p - k_sig))
    A = A - Q_b @ (Q_b.T @ A)
    U_b, _, _ = np.linalg.svd(A, full_matrices=False)
    bulk = U_b * (np.sqrt(float(n_rows)) * noise_std)
    Q_p, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return np.hstack([sig, bulk]) @ Q_p.T


def test_repeated_eigenspace_nulls_abstain_across_10_row_col_permutations():
    """Exact I_60 (m=60), equicorrelated 0.4*11^T + 0.6*I_60 (m=59), and i.i.d. draws abstain across 10 row+col perms."""
    N, p = 400, 60
    U_exact = _make_exact_orthonormal_centered(N, p, seed=42)
    assert float(np.max(np.abs((U_exact.T @ U_exact) / N - np.eye(p)))) < 1e-13

    ones = np.ones((p, 1), dtype=np.float64) / np.sqrt(float(p))
    P1 = ones @ ones.T
    Sigma_eq = 0.4 * np.ones((p, p), dtype=np.float64) + 0.6 * np.eye(p, dtype=np.float64)
    Sigma_eq_sqrt = np.sqrt(0.6 + 0.4 * p) * P1 + np.sqrt(0.6) * (np.eye(p) - P1)
    X_eq_exact = U_exact @ Sigma_eq_sqrt
    ev_eq = np.sort(np.linalg.eigvalsh((X_eq_exact.T @ X_eq_exact) / N))
    assert abs(float(ev_eq[-1]) - (0.6 + 0.4 * p)) < 1e-12
    assert float(ev_eq[-2] - ev_eq[0]) < 1e-12  # exact multiplicity m = 59

    rng_iid = np.random.default_rng(777)
    X_iid_I = rng_iid.standard_normal((N, p))
    X_iid_eq = rng_iid.standard_normal((N, p)) @ Sigma_eq_sqrt

    for tag, X_null, base_seed in [
        ("exact_I60", U_exact, 1000),
        ("exact_equicorr60_m59", X_eq_exact, 1100),
        ("iid_I60", X_iid_I, 1200),
        ("iid_equicorr60_m59", X_iid_eq, 1300),
    ]:
        for k in range(10):
            rk = np.random.default_rng(base_seed + k)
            rp = rk.permutation(N)
            cp = rk.permutation(p)
            m = Rheon(device="cpu", random_state=0).fit(X_null[rp][:, cp])
            assert m.abstained_ is True, f"False positive on {tag} perm {k}"
            assert np.all(np.isnan(m.pseudotime_)), f"Non-NaN pseudotime on {tag} perm {k}"


def test_repeated_eigenspace_m59_embedded_trajectory_permutation_invariance():
    """1-D trajectories inside exact m=59 (and curved m=58) p=60 isotropic noise bulk stay <= 1e-12 invariant across 10 row+col perms."""
    N, p = 600, 60
    t = np.random.default_rng(101).uniform(0.0, 1.0, N)
    r0 = int(np.argmin(t))

    cases = [
        ("filament_m59", np.column_stack([4.0 * t]), 1, 59, 314),
        ("curved_m58", np.column_stack([4.0 * t, 1.2 * np.sin(np.pi * t)]), 2, 58, 315),
    ]
    for name, sig, exp_r, m_bulk, seed in cases:
        X = _build_traj_in_exact_bulk(sig, noise_std=0.25, p=p, seed=seed)
        Xc = X - X.mean(axis=0, keepdims=True)
        ev = np.sort(np.linalg.eigvalsh((Xc.T @ Xc) / N))
        assert float(ev[m_bulk - 1] - ev[0]) < 1e-12, f"{name}: bulk eigenvalues not exact multiplicity {m_bulk}"
        assert abs(float(ev[0]) - 0.0625) < 1e-12

        m0 = Rheon(device="cpu", random_state=0).fit(X, root=r0)
        assert m0.abstained_ is False, f"{name} unexpectedly abstained"
        assert m0.sub_["gd"]["r_gd"] == exp_r
        assert float(spearmanr(t, m0.pseudotime_)[0]) > 0.98

        for k in range(10):
            rk = np.random.default_rng(3000 + seed + k)
            rp = rk.permutation(N)
            cp = rk.permutation(p)
            r_perm = int(np.where(rp == r0)[0][0])
            mk = Rheon(device="cpu", random_state=0).fit(X[rp][:, cp], root=r_perm)
            assert mk.abstained_ == m0.abstained_
            assert mk.n_terminals_ == m0.n_terminals_
            assert mk.n_cycles_ == m0.n_cycles_
            assert np.array_equal(np.sort(m0.sub_["lm_idx"]), np.sort(rp[mk.sub_["lm_idx"]]))
            assert float(np.nanmax(np.abs(m0.pseudotime_[rp] - mk.pseudotime_))) <= 1e-12
            assert float(np.nanmax(np.abs(m0.root_distance_[rp] - mk.root_distance_))) <= 1e-12


def _reconstruct_from_chunks(mat, chunk_size: int) -> np.ndarray:
    n_rows, n_cols = mat.shape
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    seen = 0
    for is_sp, s0, s1, a, b, c in _iter_count_chunks(mat, chunk_size):
        assert s0 == seen
        seen = s1
        if is_sp:
            out[s0:s1] = sp.csr_matrix((c, b, a), shape=(s1 - s0, n_cols)).toarray()
        else:
            out[s0:s1] = np.asarray(a, dtype=np.float64)
    assert seen == n_rows
    return out


def test_iter_count_chunks_coo_multi_chunk_and_zero_copy_invariants(tmp_path):
    """_iter_count_chunks handles multi-chunk coo_matrix, coo_array (incl. duplicates), dia, bsr, and keeps canonical CSR zero-copy."""
    rng = np.random.default_rng(2026)
    C_dense = rng.poisson(1.8, size=(300, 35)).astype(np.int32)
    C_csr = sp.csr_matrix(C_dense)
    C_csr.sum_duplicates()
    assert C_csr.has_canonical_format

    # Verify canonical CSR stays zero-copy
    for is_sp, _, _, _, _, c in _iter_count_chunks(C_csr, chunk_size=64):
        assert is_sp is True
        if c.size > 0:
            assert np.shares_memory(c, C_csr.data)

    # Verify multi-chunk parity across COO/CSR/CSC/DIA/BSR/dense
    formats = [
        ("dense", C_dense),
        ("csr_matrix", C_csr),
        ("csc_matrix", sp.csc_matrix(C_dense)),
        ("coo_matrix", sp.coo_matrix(C_dense)),
        ("coo_array", sp.coo_array(C_dense)),
        ("csr_array", sp.csr_array(C_dense)),
        ("csc_array", sp.csc_array(C_dense)),
        ("bsr_matrix", sp.bsr_matrix(C_dense)),
    ]
    for name, mat in formats:
        rec = _reconstruct_from_chunks(mat, chunk_size=64)
        np.testing.assert_array_equal(rec, C_dense.astype(np.float64), err_msg=f"Mismatch for {name}")

    # Verify banded dia_matrix / dia_array multi-chunk parity without efficiency warnings
    C_dia = sp.diags([np.ones(35, dtype=np.int32), np.full(34, 2, dtype=np.int32)], [0, 1], shape=(300, 35), format="dia", dtype=np.int32)
    np.testing.assert_array_equal(_reconstruct_from_chunks(C_dia, chunk_size=64), C_dia.toarray().astype(np.float64))

    # Verify COO with duplicate entries sums duplicates identically to CSR
    coo_base = sp.coo_matrix(C_dense)
    dup_rows = np.concatenate([coo_base.row, np.array([0, 70, 150, 299], dtype=np.int32)])
    dup_cols = np.concatenate([coo_base.col, np.array([1, 5, 10, 3], dtype=np.int32)])
    dup_vals = np.concatenate([coo_base.data, np.array([3, 4, 5, 6], dtype=np.int32)])
    C_coo_dup = sp.coo_matrix((dup_vals, (dup_rows, dup_cols)), shape=C_dense.shape)
    C_arr_dup = sp.coo_array((dup_vals, (dup_rows, dup_cols)), shape=C_dense.shape)
    expected_dup = C_coo_dup.tocsr().toarray().astype(np.float64)
    np.testing.assert_array_equal(_reconstruct_from_chunks(C_coo_dup, chunk_size=64), expected_dup)
    np.testing.assert_array_equal(_reconstruct_from_chunks(C_arr_dup, chunk_size=64), expected_dup)

    # Verify backed AnnData _CSRDataset remains untouched and accurate
    anndata = pytest.importorskip("anndata")
    p_h5 = tmp_path / "counts_bk.h5ad"
    anndata.AnnData(X=C_csr).write_h5ad(p_h5)
    ad_bk = anndata.read_h5ad(p_h5, backed="r")
    try:
        np.testing.assert_array_equal(_reconstruct_from_chunks(ad_bk.X, chunk_size=64), C_dense.astype(np.float64))
    finally:
        ad_bk.file.close()


def test_coo_multi_chunk_resolve_entropy_fit_and_driver_genes():
    """End-to-end multi-chunk COO parity for resolve_counts_matrix, shannon_transcriptional_entropy, fit, and driver_genes."""
    rng = np.random.default_rng(999)
    # 1. Default chunk_size=16384 boundary (N=17,000 > 16,384) without monkeypatching
    N_big, G_big = 17_000, 12
    rows = rng.integers(0, N_big, size=60_000, dtype=np.int32)
    cols = rng.integers(0, G_big, size=60_000, dtype=np.int32)
    vals = rng.integers(1, 10, size=60_000, dtype=np.int32)
    C_big_coo = sp.coo_matrix((vals, (rows, cols)), shape=(N_big, G_big))
    C_big_arr = sp.coo_array((vals, (rows, cols)), shape=(N_big, G_big))
    C_big_csr = C_big_coo.tocsr()

    res_csr = resolve_counts_matrix(C_big_csr, warn=False)
    res_coo = resolve_counts_matrix(C_big_coo, warn=False)
    res_arr = resolve_counts_matrix(C_big_arr, warn=False)
    assert res_coo.mode == res_csr.mode == "raw_int"
    assert res_arr.mode == "raw_int"

    ent_csr = shannon_transcriptional_entropy(res_csr)
    ent_coo = shannon_transcriptional_entropy(res_coo)
    ent_arr = shannon_transcriptional_entropy(res_arr)
    np.testing.assert_allclose(ent_coo, ent_csr, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(ent_arr, ent_csr, rtol=0.0, atol=1e-13)

    # 2. log1p-transformed COO multi-chunk inversion + _RecoveredCountsView.read_rows(slice)
    C_small = rng.poisson(2.5, size=(240, 25)).astype(np.int32)
    C_log_csr = sp.csr_matrix(np.log1p(C_small.astype(np.float64)))
    C_log_coo = sp.coo_matrix(C_log_csr)
    C_log_arr = sp.coo_array(C_log_csr)
    rl_csr = resolve_counts_matrix(C_log_csr, chunk_size=64, warn=False)
    rl_coo = resolve_counts_matrix(C_log_coo, chunk_size=64, warn=False)
    rl_arr = resolve_counts_matrix(C_log_arr, chunk_size=64, warn=False)
    assert rl_coo.mode == rl_arr.mode == rl_csr.mode == "inverted_log1p"
    np.testing.assert_array_equal(rl_coo.counts.read_rows(slice(None)).toarray(), C_small)
    np.testing.assert_array_equal(rl_coo.counts.read_rows(slice(50, 140)).toarray(), C_small[50:140])
    np.testing.assert_array_equal(rl_arr.counts.read_rows(slice(None)).toarray(), C_small)

    # 3. Full Rheon.fit(X, counts=C_coo) + driver_genes(expr_coo) parity vs CSR & dense
    N = 300
    t = np.linspace(0.0, 1.0, N)
    X = np.column_stack([3.0 * t, 0.8 * np.sin(np.pi * t)]) + rng.normal(0.0, 0.05, (N, 2))
    lam = np.outer(np.linspace(1.0, 4.0, N), np.linspace(0.5, 2.5, 20))
    C_fit = rng.poisson(lam).astype(np.int32)
    C_fit_csr = sp.csr_matrix(C_fit)
    C_fit_coo = sp.coo_matrix(C_fit)
    C_fit_arr = sp.coo_array(C_fit)

    m_dense = Rheon(device="cpu", random_state=0).fit(X, counts=C_fit)
    m_csr = Rheon(device="cpu", random_state=0).fit(X, counts=C_fit_csr)
    m_coo = Rheon(device="cpu", random_state=0).fit(X, counts=C_fit_coo)
    m_arr = Rheon(device="cpu", random_state=0).fit(X, counts=C_fit_arr)
    for tag, m_alt in [("csr", m_csr), ("coo_matrix", m_coo), ("coo_array", m_arr)]:
        assert m_alt.abstained_ == m_dense.abstained_, f"abstained mismatch {tag}"
        assert m_alt.count_mode_ == m_dense.count_mode_ == "raw_int"
        np.testing.assert_allclose(m_alt.pseudotime_, m_dense.pseudotime_, rtol=0.0, atol=1e-12)

    # Multi-chunk landmark expression aggregation parity (chunk_size=64 < N=300)
    am = m_csr.sub_["argmax_lm"]
    M_lm = int(m_csr.sub_["M"])
    G_csr, m_w_csr = _aggregate_expr_to_landmarks(C_fit_csr, am, M_lm, chunk_size=64)
    G_coo, m_w_coo = _aggregate_expr_to_landmarks(C_fit_coo, am, M_lm, chunk_size=64)
    G_arr, m_w_arr = _aggregate_expr_to_landmarks(C_fit_arr, am, M_lm, chunk_size=64)
    np.testing.assert_allclose(G_coo, G_csr, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(G_arr, G_csr, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(m_w_coo, m_w_csr, rtol=0.0, atol=1e-12)

    dg_csr = m_csr.driver_genes(C_fit_csr)
    dg_coo = m_csr.driver_genes(C_fit_coo)
    dg_arr = m_csr.driver_genes(C_fit_arr)
    np.testing.assert_allclose(dg_coo["scores"], dg_csr["scores"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(dg_arr["scores"], dg_csr["scores"], rtol=0.0, atol=1e-12)
