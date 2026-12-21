"""Permanent contract tests for compact MST face, temporal nearest-tie retention,
Nystrom CPU buffer reuse, fit-time transform() dtype lock, and CSR chunk slicing."""
from __future__ import annotations

import itertools
import tracemalloc
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

from rheon import Rheon
from rheon.drivers import _iter_count_chunks
from rheon.geometry import _project_linear_streaming, nystrom_lift_streaming
from rheon.transport import (
    _exact_geodesic_costs,
    _spanning_face_basis,
    find_timecourse_roots_and_sinks,
    solve_unbalanced_wfr_timecourse,
    sparse_local_graph,
)


def _reference_v092_nystrom_lift_cpu(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    fields_1d: dict[str, np.ndarray],
    fields_2d: dict[str, np.ndarray],
    theta_lm: np.ndarray | None = None,
    batch_size: int = 16384,
    out2_dtype=None,
) -> dict:
    """Reference allocation-naive CPU Nystrom lift matching v0.9.2 arithmetic."""
    N = X_den.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)
    if out2_dtype is None:
        out2_dtype = np.float32 if N > 50000 else np.float64
    else:
        out2_dtype = np.dtype(out2_dtype).type
    out = {}
    for k in fields_1d:
        out[k] = np.full(N, np.nan, dtype=np.float64)
    for k, arr in fields_2d.items():
        out[k] = np.zeros((N, arr.shape[1]), dtype=out2_dtype)
    if theta_lm is not None:
        out["cyclic_phase"] = np.full(N, np.nan, dtype=np.float64)
    z_cell = np.empty(N, dtype=np.float64)
    argmax_lm = np.empty(N, dtype=np.int32)
    fin_1d = {k: np.isfinite(v) for k, v in fields_1d.items()}
    val_1d = {k: np.where(fin_1d[k], v, 0.0) for k, v in fields_1d.items()}
    if theta_lm is not None:
        fin_th = np.isfinite(theta_lm)
        sin_th = np.where(fin_th, np.sin(theta_lm), 0.0)
        cos_th = np.where(fin_th, np.cos(theta_lm), 0.0)
    Z_w = np.ascontiguousarray(Z, dtype=np.float64)
    z_norm2 = np.sum(Z_w * Z_w, axis=1)
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
        xb_n2 = np.sum(Xb * Xb, axis=1)
        D2 = np.maximum(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_w.T), 0.0)
        A = -D2 * inv_4eps[None, :]
        argmax_lm[s0:s1] = np.argmax(A, axis=1).astype(np.int32)
        K = np.exp(A)
        z_cell[s0:s1] = K.sum(axis=1)
        A_shift = A - np.max(A, axis=1, keepdims=True)
        W = np.exp(A_shift)
        W /= (W.sum(axis=1, keepdims=True) + 1e-30)
        for k in fields_1d:
            wf = W @ fin_1d[k].astype(np.float64)
            v = (W @ val_1d[k]) / np.maximum(wf, 1e-30)
            v[wf < 0.5] = np.nan
            out[k][s0:s1] = v
        for k, arr in fields_2d.items():
            out[k][s0:s1] = (W @ arr).astype(out2_dtype, copy=False)
        if theta_lm is not None:
            wf = W @ fin_th.astype(np.float64)
            ang = np.arctan2(W @ sin_th, W @ cos_th) % (2.0 * np.pi)
            ang[wf < 0.5] = np.nan
            out["cyclic_phase"][s0:s1] = ang
    out["z_cell"] = z_cell
    out["argmax_lm"] = argmax_lm
    return out


def test_quantized_line_exact_duplicates_zero_geodesics():
    """(a) Exact duplicates inside a non-constant component have 0.0 geodesics."""
    pts = np.repeat(np.arange(6, dtype=np.float64)[:, None], 15, axis=0)
    D = cdist(pts, pts, metric="euclidean")
    K = np.exp(-(D ** 2) / 0.5)
    mask, edge_len, D_geo = sparse_local_graph(D, K)
    dup_pairs = D == 0.0
    assert np.all(np.isfinite(D_geo))
    assert np.all(D_geo[dup_pairs] == 0.0)
    assert np.all(np.isclose(D_geo, D, atol=1e-12, rtol=1e-12))

    # Non-transitive zero chain: D[0,1]=D[1,2]=0, D[0,2]=5 -> all-zero geodesics
    D_nt = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    face, bneck, link = _spanning_face_basis(D_nt)
    assert bneck == 0.0
    D_nt_geo = _exact_geodesic_costs(D_nt, face, link)
    assert np.all(D_nt_geo == 0.0)

    # All-coincident + time labels must run cleanly without inf/NaN
    rng = np.random.default_rng(7)
    X_const = np.ones((120, 12), dtype=np.float64)
    t_lbl = np.repeat(np.array([0.0, 1.0, 2.0, 3.0]), 30)
    m = Rheon(device="cpu", random_state=0).fit(X_const, time_labels=t_lbl)
    assert m.abstained_
    assert np.all(np.isfinite(m.growth_rate_))
    assert np.all(np.isfinite(m.velocity_))

    # find_timecourse_roots_and_sinks D_geo=None fallback preserves explicit 0.0 edges
    D_dup = np.array(
        [[0.0, 0.0, 2.0], [0.0, 0.0, 2.0], [2.0, 2.0, 0.0]], dtype=np.float64
    )
    adj_t = np.array(
        [[False, True, False], [True, False, True], [False, True, False]], dtype=bool
    )
    rhos = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    eps_a = np.full(3, 0.05, dtype=np.float64)
    roots, sinks = find_timecourse_roots_and_sinks(
        rhos, D_dup, eps_a, adj_local=adj_t, D_geo=None, delta_lms=0.5
    )
    assert len(roots) >= 1 and len(sinks) >= 1


def test_positive_edge_ties_permutation_invariance():
    """(b) Tied square and multi-bridge positive-edge ties have 0/24 permutation failures."""
    # Tied unit square (all 4 sides = 1.0, diagonals = sqrt(2))
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    D_sq = cdist(sq, sq, metric="euclidean")
    K_sq = np.zeros_like(D_sq)
    adj_empty = np.zeros((4, 4), dtype=bool)
    mask0, _, geo0 = sparse_local_graph(D_sq, K_sq, adj_local=adj_empty)
    assert mask0.sum() == 8  # all 4 sides bidirectionally
    for perm in itertools.permutations(range(4)):
        p = np.array(perm)
        mask_p, _, geo_p = sparse_local_graph(
            D_sq[np.ix_(p, p)], K_sq[np.ix_(p, p)], adj_local=adj_empty
        )
        assert np.array_equal(mask_p, mask0[np.ix_(p, p)])
        assert np.allclose(geo_p, geo0[np.ix_(p, p)], atol=1e-14, rtol=0.0)

    # Two islands with 3 equal bridges
    D_br = np.full((6, 6), 5.0, dtype=np.float64)
    np.fill_diagonal(D_br, 0.0)
    for a, b in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        D_br[a, b] = D_br[b, a] = 1.0
    for a, b in [(0, 3), (1, 4), (2, 5)]:
        D_br[a, b] = D_br[b, a] = 3.0
    mask_b0, _, geo_b0 = sparse_local_graph(D_br, np.zeros_like(D_br), adj_local=np.zeros((6, 6), dtype=bool))
    rng = np.random.default_rng(11)
    for _ in range(30):
        p = rng.permutation(6)
        mask_bp, _, geo_bp = sparse_local_graph(
            D_br[np.ix_(p, p)], np.zeros_like(D_br), adj_local=np.zeros((6, 6), dtype=bool)
        )
        assert np.array_equal(mask_bp, mask_b0[np.ix_(p, p)])
        assert np.allclose(geo_bp, geo_b0[np.ix_(p, p)], atol=1e-14, rtol=0.0)

    # All-equal clique hits ultrametric shortcut cleanly
    D_clq = np.ones((8, 8), dtype=np.float64) - np.eye(8, dtype=np.float64)
    face_c, bn_c, link_c = _spanning_face_basis(D_clq)
    assert link_c is None
    assert bn_c == 1.0
    assert np.array_equal(face_c, ~np.eye(8, dtype=bool))
    assert np.array_equal(_exact_geodesic_costs(D_clq, face_c, link_c), D_clq)


def test_sub_1e8_positive_scales_no_infs():
    """(c) Scale = 1e-12 (and 1e-150) positive edges produce 0 infs and exact bottleneck."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float64)
    D_unit = cdist(pts, pts, metric="euclidean")
    adj_empty = np.zeros((4, 4), dtype=bool)
    for scale in (1e-12, 1e-150):
        D_sc = D_unit * scale
        face, bneck, link = _spanning_face_basis(D_sc)
        assert bneck == pytest.approx(scale, rel=1e-15, abs=0.0)
        mask, _, D_geo = sparse_local_graph(D_sc, np.zeros_like(D_sc), adj_local=adj_empty)
        assert np.all(np.isfinite(D_geo))
        assert np.allclose(D_geo, D_sc, rtol=1e-14, atol=0.0)
        assert mask.sum() == 6


def test_temporal_tie_five_vertex_witness_permutation_invariant():
    """(d) 5-vertex temporal-tie witness achieves max TV <= 1e-12 across all 120 permutations."""
    X = np.array(
        [[-2.0, 0.0], [-1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 0.0]],
        dtype=np.float64,
    )
    D = cdist(X, X, metric="euclidean")
    K = np.exp(-(D ** 2))
    rhos_fwd = np.array(
        [[0.0, 1.0, 4.0, 1.0, 0.0], [2.0, 0.0, 0.0, 0.0, 2.0]], dtype=np.float64
    )
    rhos_fwd /= rhos_fwd.sum(axis=1, keepdims=True)
    mass = np.arange(1, 6, dtype=np.float64)
    mass /= mass.sum()
    eps_a = np.full(5, 0.25, dtype=np.float64)
    uniq_t = np.array([0.0, 1.0], dtype=np.float64)

    for rhos in (rhos_fwd, rhos_fwd[::-1].copy()):
        ref = solve_unbalanced_wfr_timecourse(rhos, uniq_t, D, K, mass, eps_a, d_global=2.0)
        max_tv = 0.0
        max_growth = 0.0
        for perm in itertools.permutations(range(5)):
            p = np.array(perm)
            inv_p = np.argsort(p)
            res = solve_unbalanced_wfr_timecourse(
                rhos[:, p],
                uniq_t,
                D[np.ix_(p, p)],
                K[np.ix_(p, p)],
                mass[p],
                eps_a[p],
                d_global=2.0,
            )
            pi_unperm = res["Pi_total"][np.ix_(inv_p, inv_p)]
            tv = 0.5 * float(np.sum(np.abs(pi_unperm - ref["Pi_total"])))
            g_diff = float(np.max(np.abs(res["growth_lm"][inv_p] - ref["growth_lm"])))
            if tv > max_tv:
                max_tv = tv
            if g_diff > max_growth:
                max_growth = g_diff
        assert max_tv <= 1e-12, f"max TV = {max_tv}"
        assert max_growth <= 1e-12, f"max growth drift = {max_growth}"


def test_transform_fit_time_dtype_lock_across_50k_boundary():
    """(e) transform() of 200 cells standalone vs embedded in 50,001 rows differs <= 1e-13."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 1.0, 600)
    Z_lat = np.column_stack([t, 0.25 * np.sin(2.0 * np.pi * t), 0.1 * np.cos(2.0 * np.pi * t)])
    Q, _ = np.linalg.qr(rng.standard_normal((16, 3)))
    X_fit = Z_lat @ Q.T + rng.normal(0.0, 0.03, (600, 16))
    m = Rheon(device="cpu", random_state=0).fit(X_fit, root=0)
    assert not m.abstained_

    X_200 = X_fit[:200].copy()
    X_pad = rng.normal(0.0, 0.2, (50001 - 200, 16))
    X_big = np.vstack([X_200, X_pad])

    out_small = m.transform(X_200)
    out_big = m.transform(X_big)

    assert out_small["fate_probs"].dtype == out_big["fate_probs"].dtype == m.fate_probs_.dtype
    assert out_small["velocity"].dtype == out_big["velocity"].dtype == m.velocity_.dtype

    for key in ("pseudotime", "fate_probs", "fate_entropy", "growth_rate", "velocity", "p_id"):
        a = out_small[key]
        b = out_big[key][:200]
        fin = np.isfinite(a) & np.isfinite(b)
        assert np.array_equal(np.isfinite(a), np.isfinite(b))
        if np.any(fin):
            diff = float(np.max(np.abs(a[fin] - b[fin])))
            assert diff <= 1e-13, f"{key} max diff {diff} > 1e-13"

    # Also verify explicit float32 lock on _project_linear_streaming & nystrom_lift_streaming
    X_p32_s = _project_linear_streaming(X_200, m.sub_["gd"]["mean"], np.eye(16, 3), out_dtype=np.float32)
    X_p32_b = _project_linear_streaming(X_big, m.sub_["gd"]["mean"], np.eye(16, 3), out_dtype=np.float32)
    assert X_p32_s.dtype == X_p32_b.dtype == np.float32
    assert float(np.max(np.abs(X_p32_s - X_p32_b[:200]))) <= 1e-6


def test_nystrom_lift_exact_byte_equality_and_noncanonical_csr():
    """(f) nystrom_lift_streaming CPU buffer reuse is byte-identical to reference; non-canonical CSR matches."""
    rng = np.random.default_rng(1234)
    N, r, M = 3500, 16, 128
    Z = rng.normal(size=(M, r))
    own = rng.integers(0, M, size=N)
    X = Z[own] + 0.3 * rng.normal(size=(N, r))
    eps = np.full(M, 0.09 * r / 4.0) * rng.uniform(0.7, 1.4, size=M)
    f1 = {f"s{i}": rng.normal(size=M) for i in range(5)}
    f1["s1"][rng.random(M) < 0.2] = np.nan
    f1["s3"][rng.random(M) < 0.2] = np.nan
    f1["s4"][np.isnan(f1["s3"])] = np.nan
    f2 = {"fate": rng.dirichlet(np.ones(4), size=M), "vel": rng.normal(size=(M, 24))}
    theta = rng.uniform(0.0, 2.0 * np.pi, size=M)
    theta[rng.random(M) < 0.15] = np.nan

    for batch_size in (1000, 16384):
        ref = _reference_v092_nystrom_lift_cpu(X, Z, eps, f1, f2, theta_lm=theta, batch_size=batch_size)
        got = nystrom_lift_streaming(X, Z, eps, f1, f2, theta_lm=theta, device="cpu", batch_size=batch_size)
        assert set(ref.keys()) == set(got.keys())
        for k in sorted(ref.keys()):
            assert got[k].dtype == ref[k].dtype
            assert got[k].shape == ref[k].shape
            assert np.ascontiguousarray(got[k]).tobytes() == np.ascontiguousarray(ref[k]).tobytes(), (
                f"byte mismatch in {k} (batch_size={batch_size})"
            )

    # Peak allocation drop check (2-buffer reuse vs allocation-naive reference)
    X_mem = rng.normal(size=(16384, 16))
    Z_mem = rng.normal(size=(256, 16))
    eps_mem = np.full(256, 0.5, dtype=np.float64)
    f1_mem = {f"s{i}": rng.normal(size=256) for i in range(4)}
    f2_mem = {"fate": rng.dirichlet(np.ones(4), size=256)}
    tracemalloc.start()
    _reference_v092_nystrom_lift_cpu(X_mem, Z_mem, eps_mem, f1_mem, f2_mem, batch_size=16384)
    _, peak_ref = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.start()
    nystrom_lift_streaming(X_mem, Z_mem, eps_mem, f1_mem, f2_mem, device="cpu", batch_size=16384)
    _, peak_new = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_new < 0.65 * peak_ref, f"expected peak allocation drop: new={peak_new} vs ref={peak_ref}"

    # Non-canonical CSR with unsorted & duplicate column indices must sum identically without mutating input
    rows = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 4])
    cols = np.array([3, 1, 3, 2, 0, 1, 1, 0, 4, 2, 2])
    vals = np.array([2.0, 5.0, 3.0, 1.0, 4.0, 6.0, 2.0, 1.0, 7.0, 3.0, 8.0], dtype=np.float64)
    indptr = np.array([0, 3, 5, 8, 9, 11], dtype=np.int32)
    nc_csr = sp.csr_matrix((vals.copy(), cols.copy(), indptr.copy()), shape=(5, 5), copy=False)
    nc_csr.has_canonical_format = False
    nc_csr.has_sorted_indices = False
    orig_data = nc_csr.data.copy()
    orig_indices = nc_csr.indices.copy()
    orig_indptr = nc_csr.indptr.copy()
    expected_dense = nc_csr.toarray()

    rebuilt = np.zeros_like(expected_dense)
    for is_sp, s0, s1, ptr, idx, dat in _iter_count_chunks(nc_csr, chunk_size=2):
        assert is_sp
        blk = sp.csr_matrix((dat, idx, ptr), shape=(s1 - s0, 5))
        rebuilt[s0:s1] = blk.toarray()
    assert np.array_equal(rebuilt, expected_dense)
    # Input matrix must remain untouched
    assert np.array_equal(nc_csr.data, orig_data)
    assert np.array_equal(nc_csr.indices, orig_indices)
    assert np.array_equal(nc_csr.indptr, orig_indptr)
    assert not nc_csr.has_canonical_format

    # Non-CSR sparse (CSC) single-chunk fast path (s0 == 0 and s1 == n_rows)
    csc_mat = nc_csr.tocsc()
    chunks = list(_iter_count_chunks(csc_mat, chunk_size=10))
    assert len(chunks) == 1
    is_sp, s0, s1, ptr, idx, dat = chunks[0]
    assert is_sp and s0 == 0 and s1 == 5
    assert np.array_equal(sp.csr_matrix((dat, idx, ptr), shape=(5, 5)).toarray(), expected_dense)
