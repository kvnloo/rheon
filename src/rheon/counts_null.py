"""Exact Poisson and Bernoulli-saturation compositional depth-null certification when counts are supplied."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.stats import norm

from .drivers import _ResolvedCounts, resolve_counts_matrix


def _canonical_norm_subsample(
    X,
    row_idx: np.ndarray | None = None,
    max_rows: int = 1024,
) -> np.ndarray:
    """Row-permutation-, orthogonal-rotation-, and scale-invariant deterministic subsample via centered squared-norm quantiles."""
    n_tot = X.shape[0] if row_idx is None else len(row_idx)
    if n_tot <= max_rows:
        return np.arange(n_tot, dtype=np.int64) if row_idx is None else np.asarray(row_idx, dtype=np.int64)
    arr = np.asarray(X if row_idx is None else X[row_idx], dtype=np.float64)
    mu = np.mean(arr, axis=0, keepdims=True)
    d = arr - mu
    r2 = np.einsum("ij,ij->i", d, d)
    # Deterministic quantile spacing along centered squared norms (stable mergesort order)
    order = np.argsort(r2, kind="mergesort")
    pos = np.floor((np.arange(max_rows, dtype=np.float64) + 0.5) * n_tot / max_rows).astype(np.int64)
    pos = np.clip(pos, 0, n_tot - 1)
    chosen = order[pos]
    return chosen if row_idx is None else np.asarray(row_idx, dtype=np.int64)[chosen]


def _sparse_col_sum_f64(X, n_cols: int | None = None) -> np.ndarray:
    """Exact float64 column sum for dense or sparse matrices."""
    if sp.issparse(X):
        return np.asarray(X.sum(axis=0, dtype=np.float64)).ravel()
    return np.asarray(np.sum(X, axis=0, dtype=np.float64), dtype=np.float64).ravel()

def _read_rows_sparse_or_dense(X, idx: np.ndarray):
    """Extract rows indexed by ``idx`` preserving sparsity for dense, scipy.sparse, and backed matrices."""
    idx = np.asarray(idx, dtype=np.int64)
    if hasattr(X, "read_rows"):
        return X.read_rows(idx)
    if sp.issparse(X):
        return X.tocsr()[idx] if getattr(X, "format", None) != "csr" else X[idx]
    if isinstance(X, np.ndarray):
        return X[idx]
    uniq_idx, u_inv = np.unique(idx, return_inverse=True)
    blk = X[uniq_idx]
    if sp.issparse(blk):
        return blk.tocsr()[u_inv]
    return np.asarray(blk)[u_inv]


def _fit_bernoulli_cloglog_rank1(B, max_iter: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact O(nnz) maximum-likelihood fit of the rank-1 Bernoulli-saturation (complementary log-log)
    compositional null ``B_ig ~ Bernoulli(1 - exp(-alpha_i * beta_g))`` via alternating exact
    block-coordinate Newton ascent with monotone log-likelihood backtracking (zero tuning constants;
    strictly row- and column-permutation invariant).
    """
    n, g = int(B.shape[0]), int(B.shape[1])
    if sp.issparse(B):
        coo = B.tocoo()
        rows = coo.row.astype(np.int64, copy=False)
        cols = coo.col.astype(np.int64, copy=False)
    else:
        rows, cols = np.nonzero(B)
        rows = rows.astype(np.int64, copy=False)
        cols = cols.astype(np.int64, copy=False)
    rsum = np.bincount(rows, minlength=n).astype(np.float64)
    csum = np.bincount(cols, minlength=g).astype(np.float64)
    f_row = np.clip(rsum / float(g), 1.0 / float(g + 1), 1.0 - 1.0 / float(g + 1))
    f_col = np.clip(csum / float(n), 1.0 / float(n + 1), 1.0 - 1.0 / float(n + 1))
    u = np.log(np.maximum(-np.log1p(-f_row), 1e-12))
    v = np.log(np.maximum(-np.log1p(-f_col), 1e-12))
    cg = float(np.mean(u))
    u -= cg
    v += cg
    eta_sat = 40.0
    log_cap = 0.25 * float(np.log(np.finfo(np.float64).max))

    def _loglik(u_vec: np.ndarray, v_vec: np.ndarray) -> float:
        a_v = np.exp(np.clip(u_vec, -log_cap, log_cap))
        b_v = np.exp(np.clip(v_vec, -log_cap, log_cap))
        en = a_v[rows] * b_v[cols]
        # Exact cancellation: log(1 - exp(-en)) = 0 in float64 for en > 40, keeping en uncapped
        ll_nz = float(np.sum(en + np.where(en > eta_sat, 0.0, np.log(np.maximum(-np.expm1(-np.minimum(en, eta_sat)), 1e-300)))))
        return ll_nz - float(np.sum(a_v)) * float(np.sum(b_v))

    ll_cur = _loglik(u, v)
    for _ in range(max_iter):
        alpha = np.exp(np.clip(u, -log_cap, log_cap))
        beta = np.exp(np.clip(v, -log_cap, log_cap))
        sum_b = float(np.sum(beta))
        en = alpha[rows] * beta[cols]
        en_s = np.minimum(en, eta_sat)
        ex = np.where(en > eta_sat, 0.0, np.exp(-en_s))
        p = -np.expm1(-en_s)
        ct = np.where(en > eta_sat, en, np.where(en > 1e-7, en / np.maximum(p, 1e-300), 1.0 + 0.5 * en))
        s_u = np.bincount(rows, weights=ct, minlength=n) - alpha * sum_b
        h_u = -s_u + np.bincount(rows, weights=ct * ct * ex, minlength=n)
        du = np.where(h_u > 1e-12, s_u / np.maximum(h_u, 1e-12), 0.0)
        step = 1.0
        u_try = u
        ll_try = ll_cur
        while step >= 1e-4:
            u_cand = np.clip(u + step * du, -log_cap, log_cap)
            ll_cand = _loglik(u_cand, v)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12 * abs(ll_cur):
                u_try = u_cand
                ll_try = ll_cand
                break
            step *= 0.5
        du_max = float(np.max(np.abs(u_try - u)))
        u = u_try
        ll_cur = ll_try
        cg = float(np.mean(u))
        u -= cg
        v = np.clip(v + cg, -log_cap, log_cap)

        alpha = np.exp(np.clip(u, -log_cap, log_cap))
        beta = np.exp(np.clip(v, -log_cap, log_cap))
        sum_a = float(np.sum(alpha))
        en = alpha[rows] * beta[cols]
        en_s = np.minimum(en, eta_sat)
        ex = np.where(en > eta_sat, 0.0, np.exp(-en_s))
        p = -np.expm1(-en_s)
        ct = np.where(en > eta_sat, en, np.where(en > 1e-7, en / np.maximum(p, 1e-300), 1.0 + 0.5 * en))
        s_v = np.bincount(cols, weights=ct, minlength=g) - beta * sum_a
        h_v = -s_v + np.bincount(cols, weights=ct * ct * ex, minlength=g)
        dv = np.where(h_v > 1e-12, s_v / np.maximum(h_v, 1e-12), 0.0)
        step = 1.0
        v_try = v
        ll_try = ll_cur
        while step >= 1e-4:
            v_cand = np.clip(v + step * dv, -log_cap, log_cap)
            ll_cand = _loglik(u, v_cand)
            if np.isfinite(ll_cand) and ll_cand >= ll_cur - 1e-12 * abs(ll_cur):
                v_try = v_cand
                ll_try = ll_cand
                break
            step *= 0.5
        dv_max = float(np.max(np.abs(v_try - v)))
        v = v_try
        ll_cur = ll_try
        if max(du_max, dv_max) < tol:
            break
    return np.exp(np.clip(u, -log_cap, log_cap)), np.exp(np.clip(v, -log_cap, log_cap))


def _is_poisson_compositional_null(
    X_sub: np.ndarray,
    counts,
    counts_idx: np.ndarray | None = None,
    seed: int = 0,
    max_cells: int = 1024,
    col_chunk: int = 4096,
) -> dict:
    """
    Test whether a non-static embedding ``X_sub`` is an unstabilized-normalization depth artifact
    of a pure rank-1 Poisson/multinomial UMI count matrix ``C_ij ~ Poisson(L_i * p_g)`` (or
    homogeneous binomial thinning thereof) in bounded ``O(max_cells * col_chunk)`` RAM:

      1. Subsamples up to ``max_cells`` rows canonically via centered squared-norm ranks of
         ``X_sub`` (row-permutation-, rotation-, and scale-invariant) and verifies exact integer
         UMI counts via ``resolve_counts_matrix`` (raw integers or invertible normalized/log1p).
      2. Streams the truncated Pearson residual matrix ``R_ij = (C_ij - mu_ij) / sqrt(max(mu_ij, 1))``
         (``mu_ij = L_i * g_j / sum(L)``) in ``col_chunk`` gene blocks to accumulate its exact
         ``n x n`` Gram matrix ``K_R = R R^T`` and exact Bandeira-van Handel inhomogeneous variance
         profile edge ``sigma_row + sigma_col`` (with ``v_ij = min(mu_ij, 1)``) plus the 99%
         Tracy-Widom TW1 finite-sample fluctuation bound.
      3. When ``sigma_1(R)`` lies inside the Poisson bulk, confirms that ``X_sub`` is genuinely
         coupled to ``counts`` (not an independent modality) via the exact depth-residualized
         Haar O(n - p) RV trace z-test between ``X_r = (I - P_L) X_s`` and ``K_Rr = (I - P_L) K_R (I - P_L)``
         (where ``P_L`` projects onto the cubic polynomial span of ``log(L)``), and confirms that
         ``X_r`` itself carries no independent non-static manifold structure.
    """
    n_sub = int(X_sub.shape[0])
    if n_sub < 16 or counts is None:
        return {"is_null": False}
    n_cols_c = counts.n_cols if isinstance(counts, _ResolvedCounts) else counts.shape[1]
    if n_cols_c < 4:
        return {"is_null": False}
    row_idx = np.arange(n_sub, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    if n_sub > max_cells:
        loc = _canonical_norm_subsample(X_sub, None, max_rows=max_cells)
        Xs = np.asarray(X_sub[loc], dtype=np.float64)
        c_idx = row_idx[loc]
    else:
        Xs = np.asarray(X_sub, dtype=np.float64)
        c_idx = row_idx

    is_binary = False
    if isinstance(counts, _ResolvedCounts):
        if counts.is_usable:
            Cs = _read_rows_sparse_or_dense(counts.counts, c_idx)
        elif counts.mode == "binary_01" and counts.binary_counts is not None:
            is_binary = True
            Cs = _read_rows_sparse_or_dense(counts.binary_counts, c_idx)
        else:
            return {"is_null": False, "count_mode": counts.mode}
    else:
        Cs_raw = _read_rows_sparse_or_dense(counts, c_idx)
        res_c = resolve_counts_matrix(Cs_raw, warn=True)
        if res_c.is_usable:
            Cs = (
                res_c.counts.read_rows(slice(None))
                if hasattr(res_c.counts, "read_rows")
                else res_c.counts
            )
        elif res_c.mode == "binary_01" and res_c.binary_counts is not None:
            is_binary = True
            Cs = (
                res_c.binary_counts.read_rows(slice(None))
                if hasattr(res_c.binary_counts, "read_rows")
                else res_c.binary_counts
            )
        else:
            return {"is_null": False, "count_mode": res_c.mode}

    is_sp = sp.issparse(Cs)
    if is_sp:
        Cs.sum_duplicates()
    if is_binary:
        if is_sp:
            Cs = Cs.tocsr(copy=True)
            Cs.data = (Cs.data > 0.0).astype(np.float64)
            Cs.eliminate_zeros()
        else:
            Cs = (np.asarray(Cs, dtype=np.float64) > 0.0).astype(np.float64)
        while True:
            rsum = np.asarray(Cs.sum(axis=1)).ravel() if is_sp else Cs.sum(axis=1)
            keep_r = (rsum > 0.0) & (rsum < float(Cs.shape[1]))
            if int(np.count_nonzero(keep_r)) < 16:
                return {"is_null": False, "count_mode": "binary_01"}
            changed = False
            if not np.all(keep_r):
                Cs = Cs[keep_r]
                Xs = Xs[keep_r]
                changed = True
            gsum = np.asarray(_sparse_col_sum_f64(Cs, Cs.shape[1])).ravel() if is_sp else Cs.sum(axis=0)
            keep_c = (gsum > 0.0) & (gsum < float(Cs.shape[0]))
            if int(np.count_nonzero(keep_c)) < 4:
                return {"is_null": False, "count_mode": "binary_01"}
            if not np.all(keep_c):
                Cs = Cs[:, np.where(keep_c)[0]]
                changed = True
            if not changed:
                break
        if is_sp:
            Cs = Cs.tocsc()
        n, g_nz = int(Cs.shape[0]), int(Cs.shape[1])

        alpha, beta = _fit_bernoulli_cloglog_rank1(Cs)
        eta_cap = -float(np.log(np.finfo(np.float64).eps))
        max_v = 0.0
        for j0 in range(0, g_nz, col_chunk):
            j1 = min(g_nz, j0 + col_chunk)
            eta_b = np.minimum(np.outer(alpha, beta[j0:j1]), eta_cap)
            vb = (-np.expm1(-eta_b)) * np.exp(-eta_b)
            mv = float(np.max(vb))
            if mv > max_v:
                max_v = mv
        if max_v <= 1e-30:
            return {"is_null": False, "count_mode": "binary_01"}
        inv_sd = 1.0 / float(np.sqrt(max_v))

        K_R = np.zeros((n, n), dtype=np.float64)
        K_P = np.zeros((n, n), dtype=np.float64)
        row_vsum = np.zeros(n, dtype=np.float64)
        col_vmax = 0.0
        for j0 in range(0, g_nz, col_chunk):
            j1 = min(g_nz, j0 + col_chunk)
            eta_b = np.minimum(np.outer(alpha, beta[j0:j1]), eta_cap)
            pb = -np.expm1(-eta_b)
            pb_c = pb - pb.mean(axis=0, keepdims=True)
            K_P += pb_c @ pb_c.T
            vb = (pb * np.exp(-eta_b)) / max_v
            row_vsum += vb.sum(axis=1)
            cm = float(np.max(vb.sum(axis=0)))
            if cm > col_vmax:
                col_vmax = cm
            cb = Cs[:, j0:j1].toarray().astype(np.float64, copy=False) if is_sp else Cs[:, j0:j1]
            rb = (cb - pb) * inv_sd
            K_R += rb @ rb.T
        K_R = 0.5 * (K_R + K_R.T)
        K_P = 0.5 * (K_P + K_P.T)

        sv1 = float(np.sqrt(max(float(eigh(K_R, eigvals_only=True)[-1]), 0.0)))
        sr = float(np.sqrt(max(float(np.max(row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio, "count_mode": "binary_01"}

        log_l = np.log(np.maximum(alpha, 1e-300))
    else:
        vals = None if is_sp else np.asarray(Cs, dtype=np.float64)
        L = np.asarray(Cs.astype(np.float64, copy=False).sum(axis=1)).ravel() if is_sp else vals.sum(axis=1)
        keep_r = L > 0.0
        if int(np.count_nonzero(keep_r)) < 16:
            return {"is_null": False}
        if not np.all(keep_r):
            Cs = Cs[keep_r] if is_sp else vals[keep_r]
            Xs = Xs[keep_r]
            L = L[keep_r]
        elif not is_sp:
            Cs = vals
        gsum = np.asarray(_sparse_col_sum_f64(Cs, Cs.shape[1])).ravel() if is_sp else Cs.sum(axis=0)
        nz_cols = np.where(gsum > 0.0)[0]
        if nz_cols.size < 4:
            return {"is_null": False}
        Cs = Cs[:, nz_cols].tocsc() if is_sp else Cs[:, nz_cols]
        gsum = gsum[nz_cols]

        n = int(len(L))
        g_nz = int(len(gsum))
        tot = float(np.sum(L))
        if tot <= 0.0:
            return {"is_null": False}

        K_R = np.zeros((n, n), dtype=np.float64)
        row_vsum = np.zeros(n, dtype=np.float64)
        col_vmax = 0.0
        for j0 in range(0, g_nz, col_chunk):
            j1 = min(g_nz, j0 + col_chunk)
            mu_b = np.outer(L, gsum[j0:j1]) / tot
            vb = np.minimum(mu_b, 1.0)
            row_vsum += vb.sum(axis=1)
            cm = float(np.max(vb.sum(axis=0)))
            if cm > col_vmax:
                col_vmax = cm
            cb = Cs[:, j0:j1].toarray().astype(np.float64, copy=False) if is_sp else np.asarray(Cs[:, j0:j1], dtype=np.float64)
            rb = (cb - mu_b) / np.sqrt(np.maximum(mu_b, 1.0))
            K_R += rb @ rb.T
        K_R = 0.5 * (K_R + K_R.T)

        sv1 = float(np.sqrt(max(float(eigh(K_R, eigvals_only=True)[-1]), 0.0)))
        sr = float(np.sqrt(max(float(np.max(row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio}

        log_l = np.log(L)
    std_l = float(np.std(log_l))
    if std_l > 1e-12:
        lz = (log_l - float(np.mean(log_l))) / std_l
        if is_binary:
            # Exact column space of the fitted Bernoulli-saturation mean matrix E[B | alpha]
            evals_p, evecs_p = eigh(K_P)
            tr_p = float(np.sum(np.maximum(evals_p, 0.0)))
            keep_p = evals_p > (1e-6 * max(tr_p, 1e-30))
            cols_b = [np.ones(n, dtype=np.float64), lz]
            if np.any(keep_p):
                cols_b.append(evecs_p[:, keep_p][:, ::-1])
            basis = np.column_stack(cols_b)
        else:
            basis = np.column_stack([np.ones(n, dtype=np.float64), lz, lz * lz, lz * lz * lz])
        q_b, r_b = np.linalg.qr(basis, mode="reduced")
        diag_r = np.abs(np.diag(r_b))
        q_b = q_b[:, diag_r > 1e-10 * max(float(diag_r[0]), 1e-30)]
    else:
        q_b = np.full((n, 1), 1.0 / np.sqrt(float(n)), dtype=np.float64)

    Xr = Xs - q_b @ (q_b.T @ Xs)
    kq = K_R @ q_b
    qtkq = q_b.T @ kq
    K_Rr = K_R - kq @ q_b.T - q_b @ kq.T + q_b @ qtkq @ q_b.T
    m_dof = float(n - int(q_b.shape[1]))
    if m_dof < 4.0:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}
    K_X = Xr @ Xr.T
    tr_x = float(np.trace(K_X))
    tr_r = float(np.trace(K_Rr))
    vx = max(float(np.sum(K_X * K_X)) - (tr_x * tr_x) / m_dof, 0.0)
    vr = max(float(np.sum(K_Rr * K_Rr)) - (tr_r * tr_r) / m_dof, 0.0)
    if vx <= 1e-30 or vr <= 1e-30:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}

    # Exact Weingarten / Haar O(n - p) moments of tr(K_X K_Rr) inside the depth-orthogonal subspace
    s_obs = float(np.sum(K_X * K_Rr))
    e_s = (tr_x * tr_r) / m_dof
    var_s = (2.0 / ((m_dof - 1.0) * (m_dof + 2.0))) * vx * vr
    z_rv = (s_obs - e_s) / float(np.sqrt(max(var_s, 1e-30)))
    if z_rv <= float(norm.isf(0.001)):
        return {"is_null": False, "poisson_mp_ratio": mp_ratio, "counts_coupling_z": z_rv}

    if is_binary:
        Xr = Xr / np.sqrt(np.maximum(row_vsum, 1e-12))[:, None]
    from .geometry import Projection, project
    from .support import certify
    pr = project(Xr)
    tw_noise = _mp_tw_bulk_noise(pr.values, int(round(m_dof)), int(Xr.shape[1]))
    pr_exc = Projection(
        center=pr.center,
        mantissa=pr.mantissa,
        axes=pr.axes,
        values=pr.values,
        scores=pr.scores,
        order=pr.order,
        noise=max(float(pr.noise), tw_noise),
        exponent=pr.exponent,
        measured_sites=pr.measured_sites,
    )
    sup_r = certify(pr_exc)
    return {
        "is_null": bool(not sup_r.active),
        "poisson_mp_ratio": mp_ratio,
        "counts_coupling_z": z_rv,
    }


def _mp_median(beta: float) -> float:
    """Exact Marchenko-Pastur distribution median for aspect ratio beta in (0, 1]."""
    lo_e = (1.0 - float(np.sqrt(beta))) ** 2
    hi_e = (1.0 + float(np.sqrt(beta))) ** 2
    u, w = np.polynomial.legendre.leggauss(64)
    a, b = lo_e, hi_e
    for _ in range(50):
        mid = 0.5 * (a + b)
        t = 0.5 * (mid - lo_e) * u + 0.5 * (mid + lo_e)
        pdf = np.sqrt(np.maximum((hi_e - t) * (t - lo_e), 0.0)) / (2.0 * np.pi * beta * np.maximum(t, 1e-300))
        if float(0.5 * (mid - lo_e) * np.sum(w * pdf)) < 0.5:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _mp_tw_bulk_noise(values: np.ndarray, n_dof: int, d_cols: int) -> float:
    """Exact Marchenko-Pastur + Tracy-Widom 99.9% upper bulk edge calibrated to the median eigenvalue."""
    n_r = max(int(n_dof), 2)
    d_r = max(int(d_cols), 1)
    k_nz = min(n_r, d_r, len(values))
    if k_nz < 2:
        return 0.0
    med = float(np.median(values[:k_nz]))
    if med <= 1e-30:
        return 0.0
    beta = min(n_r, d_r) / max(n_r, d_r)
    mp_med = _mp_median(beta)
    s2 = med / (float(max(n_r, d_r)) * mp_med)
    sm = float(np.sqrt(n_r))
    sp_ = float(np.sqrt(d_r))
    edge = (sm + sp_) ** 2 + 2.0234 * (sm + sp_) * ((1.0 / sm + 1.0 / sp_) ** (1.0 / 3.0))
    return float(s2 * edge)

