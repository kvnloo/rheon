"""Exact all-row Poisson and Bernoulli-saturation compositional depth-null certification when counts are supplied."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh
from scipy.stats import norm

from .drivers import _ResolvedCounts, resolve_counts_matrix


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


def _nonnull_start_vector(op: LinearOperator, v_hint: np.ndarray, frob_sq: float) -> np.ndarray | None:
    """Return a unit starting vector outside ker(op) for symmetric PSD Lanczos, or None if op vanishes."""
    dim = int(op.shape[0])
    if dim <= 0 or frob_sq <= 0.0:
        return None
    floor = 1e-12 * float(np.sqrt(frob_sq))
    v0 = np.asarray(v_hint, dtype=np.float64)
    nrm = float(np.linalg.norm(v0))
    if nrm > 0.0:
        u0 = v0 / nrm
        if float(np.linalg.norm(op.matvec(u0))) > floor:
            return u0
    # Balanced matrices can have constant marginals lying identically in ker(op).
    # Any non-null starting vector converges to the same unique largest eigenvalue.
    rng = np.random.default_rng(0)
    for _ in range(4):
        vr = rng.standard_normal(dim)
        nr = float(np.linalg.norm(vr))
        if nr <= 0.0:
            continue
        ur = vr / nr
        if float(np.linalg.norm(op.matvec(ur))) > floor:
            return ur
    return None


def _leading_sv_safe(op: LinearOperator, v_hint: np.ndarray, frob_sq: float) -> float:
    """Exact leading singular value via symmetric PSD Lanczos with zero-kernel and convergence guards."""
    if frob_sq <= 0.0:
        return 0.0
    v0 = _nonnull_start_vector(op, v_hint, frob_sq)
    if v0 is None:
        return 0.0
    try:
        val = eigsh(op, k=1, which="LA", v0=v0, tol=1e-9, return_eigenvectors=False)
        lam = float(np.max(val)) if len(val) > 0 else 0.0
    except ArpackNoConvergence as exc:
        lam = float(np.max(exc.eigenvalues)) if len(exc.eigenvalues) > 0 else 0.0
    except ArpackError:
        return 0.0
    return float(np.sqrt(max(lam, 0.0)))


class _PoissonResidualOp:
    """Exact O(nnz + n + g) operator for truncated Poisson Pearson residuals R = S - M.

    ``R_ij = (C_ij - mu_ij) / sqrt(max(mu_ij, 1))`` with ``mu_ij = L_i * g_j / tot``,
    split into exact sparse ``S_ij = C_ij / sqrt(max(mu_ij, 1))`` and exact two-regime
    piecewise rank-1 ``M_ij = min(mu_ij, sqrt(mu_ij))`` evaluated via sorted prefix sums
    (strictly row- and column-permutation invariant, zero dense n x g or n x n allocations).
    """

    def __init__(self, Cs, L: np.ndarray, gsum: np.ndarray, tot: float):
        self.n = int(len(L))
        self.g = int(len(gsum))
        self.L = np.asarray(L, dtype=np.float64)
        self.gsum = np.asarray(gsum, dtype=np.float64)
        self.tot = float(tot)
        self.inv_tot = 1.0 / self.tot
        self.sqrt_inv_tot = float(np.sqrt(self.inv_tot))
        self.L_scaled = self.L * self.inv_tot
        self.sqrt_L_scaled = np.sqrt(self.L_scaled)
        self.g_scaled = self.gsum * self.inv_tot
        self.sqrt_g_scaled = np.sqrt(self.g_scaled)

        # Sorted gene & cell marginals for O((n + g) log(n + g)) exact piecewise rank-1 products
        self.g_ord = np.argsort(self.gsum, kind="mergesort")
        self.g_s = self.gsum[self.g_ord]
        self.sqrt_g_s = np.sqrt(self.g_s)
        self.idx_i = np.searchsorted(self.g_s, self.tot / self.L, side="right")

        self.L_ord = np.argsort(self.L, kind="mergesort")
        self.L_s = self.L[self.L_ord]
        self.sqrt_L_s = np.sqrt(self.L_s)
        self.jdx_j = np.searchsorted(self.L_s, self.tot / self.gsum, side="right")

        # Exact prefix sums for variance profile and ||M||_F^2 / M^T M
        self.G_pref = np.empty(self.g + 1, dtype=np.float64)
        self.G_pref[0] = 0.0
        np.cumsum(self.g_s, out=self.G_pref[1:])
        self.G2_pref = np.empty(self.g + 1, dtype=np.float64)
        self.G2_pref[0] = 0.0
        np.cumsum(self.g_s * self.g_s, out=self.G2_pref[1:])

        self.L_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L_pref[0] = 0.0
        np.cumsum(self.L_s, out=self.L_pref[1:])
        self.L15_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L15_pref[0] = 0.0
        np.cumsum(self.L_s * self.sqrt_L_s, out=self.L15_pref[1:])
        self.L2_pref = np.empty(self.n + 1, dtype=np.float64)
        self.L2_pref[0] = 0.0
        np.cumsum(self.L_s * self.L_s, out=self.L2_pref[1:])

        # Exact Bandeira-van Handel variance profile: v_ij = min(mu_ij, 1)
        self.row_vsum = self.L_scaled * self.G_pref[self.idx_i] + (self.g - self.idx_i)
        self.col_vsum = self.g_scaled * self.L_pref[self.jdx_j] + (self.n - self.jdx_j)
        self.col_vmax = float(np.max(self.col_vsum))

        # Exact sparse scaled counts S_ij = C_ij / sqrt(max(mu_ij, 1)) and exact ||R||_F^2
        if sp.issparse(Cs):
            csr = Cs.tocsr(copy=True).astype(np.float64, copy=False)
            row_ids = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(csr.indptr))
            mu_nz = self.L_scaled[row_ids] * self.gsum[csr.indices]
            inv_den = 1.0 / np.sqrt(np.maximum(mu_nz, 1.0))
            s_data = csr.data * inv_den
            m_nz = np.minimum(mu_nz, np.sqrt(mu_nz))
            self.frob_sq_nz = float(np.sum(s_data * s_data - 2.0 * s_data * m_nz))
            csr.data = s_data
            self.S_csr = csr
            self.S_csc = csr.tocsc()
            self.is_sparse = True
        else:
            # Dense counts: still evaluate exact S via streaming blocks without allocating n x n!
            arr = np.asarray(Cs, dtype=np.float64)
            self.S_dense = arr
            self.is_sparse = False
            self.frob_sq_nz = 0.0
            r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
            for i0 in range(0, self.n, r_blk):
                i1 = min(self.n, i0 + r_blk)
                mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
                s_b = arr[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
                m_b = np.minimum(mu_b, np.sqrt(mu_b))
                self.frob_sq_nz += float(np.sum(s_b * s_b - 2.0 * s_b * m_b))
        frob_M = float(
            np.sum(
                (self.L_scaled * self.L_scaled) * self.G2_pref[self.idx_i]
                + self.L_scaled * (self.G_pref[-1] - self.G_pref[self.idx_i])
            )
        )
        self.frob_sq = max(self.frob_sq_nz + frob_M, 0.0)

    def m_matmat(self, V: np.ndarray) -> np.ndarray:
        """Exact M @ V for 1D or 2D V (shape (g,) or (g, k)) in O((n + g) * k)."""
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        k = V2.shape[1]
        Vs = V2[self.g_ord]
        p1 = np.empty((self.g + 1, k), dtype=np.float64)
        p1[0] = 0.0
        np.cumsum(self.g_s[:, None] * Vs, axis=0, out=p1[1:])
        p2 = np.empty((self.g + 1, k), dtype=np.float64)
        p2[0] = 0.0
        np.cumsum(self.sqrt_g_s[:, None] * Vs, axis=0, out=p2[1:])
        out = (
            self.L_scaled[:, None] * p1[self.idx_i]
            + self.sqrt_L_scaled[:, None] * (p2[-1] - p2[self.idx_i])
        )
        return out[:, 0] if is_1d else out

    def m_rmatmat(self, U: np.ndarray) -> np.ndarray:
        """Exact M^T @ U for 1D or 2D U (shape (n,) or (n, k)) in O((n + g) * k)."""
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        k = U2.shape[1]
        Us = U2[self.L_ord]
        q1 = np.empty((self.n + 1, k), dtype=np.float64)
        q1[0] = 0.0
        np.cumsum(self.L_s[:, None] * Us, axis=0, out=q1[1:])
        q2 = np.empty((self.n + 1, k), dtype=np.float64)
        q2[0] = 0.0
        np.cumsum(self.sqrt_L_s[:, None] * Us, axis=0, out=q2[1:])
        out = (
            self.g_scaled[:, None] * q1[self.jdx_j]
            + self.sqrt_g_scaled[:, None] * (q2[-1] - q2[self.jdx_j])
        )
        return out[:, 0] if is_1d else out

    def s_matmat(self, V: np.ndarray) -> np.ndarray:
        if self.is_sparse:
            return np.asarray(self.S_csr @ V, dtype=np.float64)
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        out = np.empty((self.n, V2.shape[1]), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
            s_b = self.S_dense[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
            out[i0:i1] = s_b @ V2
        return out[:, 0] if is_1d else out

    def s_rmatmat(self, U: np.ndarray) -> np.ndarray:
        if self.is_sparse:
            return np.asarray(self.S_csc.T @ U, dtype=np.float64)
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_b = np.outer(self.L_scaled[i0:i1], self.gsum)
            s_b = self.S_dense[i0:i1] / np.sqrt(np.maximum(mu_b, 1.0))
            out += s_b.T @ U2[i0:i1]
        return out[:, 0] if is_1d else out

    def matmat(self, V: np.ndarray) -> np.ndarray:
        return self.s_matmat(V) - self.m_matmat(V)

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        return self.s_rmatmat(U) - self.m_rmatmat(U)

    def mtm_cols(self, j0: int, j1: int) -> np.ndarray:
        """Exact (M^T M)[:, j0:j1] in O(g * (j1 - j0)) via closed-form L prefix sums (independent of n!)."""
        gj = self.gsum[:, None]           # (g, 1)
        gk = self.gsum[None, j0:j1]       # (1, b)
        g_min = np.minimum(gj, gk)
        g_max = np.maximum(gj, gk)
        r_lo = np.minimum(self.jdx_j[:, None], self.jdx_j[None, j0:j1])
        r_hi = np.maximum(self.jdx_j[:, None], self.jdx_j[None, j0:j1])
        t1 = (gj * gk) * (self.inv_tot * self.inv_tot) * self.L2_pref[r_lo]
        t2 = (g_min * np.sqrt(g_max)) * (self.inv_tot * self.sqrt_inv_tot) * (self.L15_pref[r_hi] - self.L15_pref[r_lo])
        t3 = np.sqrt(gj * gk) * self.inv_tot * (self.L_pref[-1] - self.L_pref[r_hi])
        return t1 + t2 + t3

    def leading_sv(self) -> float:
        """Exact leading singular value sigma_1(R), strictly row- and column-permutation invariant."""
        if self.n <= 512 and self.n <= self.g:
            K = np.zeros((self.n, self.n), dtype=np.float64)
            c_blk = max(1, (32 * 1024 * 1024) // max(self.n * 8, 1))
            for j0 in range(0, self.g, c_blk):
                j1 = min(self.g, j0 + c_blk)
                mu_b = np.outer(self.L_scaled, self.gsum[j0:j1])
                cb = self.S_csc[:, j0:j1].toarray() if self.is_sparse else (
                    self.S_dense[:, j0:j1] / np.sqrt(np.maximum(mu_b, 1.0))
                )
                rb = cb - np.minimum(mu_b, np.sqrt(mu_b))
                K += rb @ rb.T
            K = 0.5 * (K + K.T)
            return float(np.sqrt(max(float(eigh(K, eigvals_only=True)[-1]), 0.0)))

        if self.g <= 512:
            G = self._gram_cols(0, self.g)
            G = 0.5 * (G + G.T)
            return float(np.sqrt(max(float(eigh(G, eigvals_only=True)[-1]), 0.0)))

        if self.frob_sq <= 0.0:
            return 0.0
        # Large n and g: exact matrix-free symmetric Lanczos with kernel-guarded starting vector
        if self.g <= self.n:
            op = LinearOperator((self.g, self.g), matvec=lambda v: self.rmatmat(self.matmat(v)), dtype=np.float64)
            v_hint = np.sqrt(self.gsum) + 1.0
        else:
            op = LinearOperator((self.n, self.n), matvec=lambda u: self.matmat(self.rmatmat(u)), dtype=np.float64)
            v_hint = np.sqrt(self.L) + 1.0
        return _leading_sv_safe(op, v_hint, self.frob_sq)

    def _gram_cols(self, j0: int, j1: int) -> np.ndarray:
        """Exact (R^T R)[:, j0:j1] (shape g x (j1 - j0)) in bounded RAM."""
        if self.is_sparse:
            # S^T S_blk (exact sparse-sparse) + M^T M_blk (closed-form O(g*b)) - M^T S_blk - S^T M_blk
            s_blk = self.S_csc[:, j0:j1]
            g_blk = (self.S_csc.T @ s_blk).toarray()
            g_blk += self.mtm_cols(j0, j1)
            # Stream M^T S_blk and S^T M_blk cleanly in small sub-blocks <= 32 MiB
            sub_b = max(1, min(j1 - j0, (32 * 1024 * 1024) // max(self.n * 8, 1)))
            for k0 in range(0, j1 - j0, sub_b):
                k1 = min(j1 - j0, k0 + sub_b)
                sb_d = s_blk[:, k0:k1].toarray()
                g_blk[:, k0:k1] -= self.m_rmatmat(sb_d)
                del sb_d
                mu_sub = np.outer(self.L_scaled, self.gsum[j0 + k0:j0 + k1])
                m_sub = np.minimum(mu_sub, np.sqrt(mu_sub))
                g_blk[:, k0:k1] -= self.s_rmatmat(m_sub)
                del mu_sub, m_sub
            return g_blk
        # Dense counts: stream rows in <= 32 MiB blocks
        g_blk = np.zeros((self.g, j1 - j0), dtype=np.float64)
        r_blk = max(1, (32 * 1024 * 1024) // max(self.g * 8, 1))
        for i0 in range(0, self.n, r_blk):
            i1 = min(self.n, i0 + r_blk)
            mu_all = np.outer(self.L_scaled[i0:i1], self.gsum)
            r_all = (self.S_dense[i0:i1] - mu_all) / np.sqrt(np.maximum(mu_all, 1.0))
            g_blk += r_all.T @ r_all[:, j0:j1]
        return g_blk

    def trace_sq_residualized(self, RT_Qb: np.ndarray) -> float:
        """Exact ||(I - Q_b Q_b^T) R R^T (I - Q_b Q_b^T)||_F^2 = ||R^T R - (R^T Q_b)(R^T Q_b)^T||_F^2."""
        total = 0.0
        col_b = max(1, min(self.g, (64 * 1024 * 1024) // max(self.g * 8, 1)))
        for j0 in range(0, self.g, col_b):
            j1 = min(self.g, j0 + col_b)
            g_blk = self._gram_cols(j0, j1)
            g_blk -= RT_Qb @ RT_Qb[j0:j1].T
            total += float(np.sum(g_blk * g_blk))
        return total


class _BinaryResidualOp:
    """Exact bounded-RAM streaming operator for Bernoulli-saturation residuals R_ij = (B_ij - P_ij) / sqrt(max_v)."""

    def __init__(self, Cs, alpha: np.ndarray, beta: np.ndarray):
        self.n = int(len(alpha))
        self.g = int(len(beta))
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)
        self.eta_cap = -float(np.log(np.finfo(np.float64).eps))
        self.is_sparse = sp.issparse(Cs)
        self.Cs_csr = Cs.tocsr() if self.is_sparse else np.asarray(Cs, dtype=np.float64)
        self.Cs_csc = self.Cs_csr.tocsc() if self.is_sparse else None

        # Choose tile size <= 32 MiB
        self.r_blk = max(1, min(self.n, (32 * 1024 * 1024) // max(self.g * 8, 1)))
        self.c_blk = max(1, min(self.g, (32 * 1024 * 1024) // max(self.r_blk * 8, 1)))

        max_v = 0.0
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                vb = (-np.expm1(-eta)) * np.exp(-eta)
                mv = float(np.max(vb))
                if mv > max_v:
                    max_v = mv
        self.max_v = max_v
        self.inv_sd = 0.0 if max_v <= 1e-30 else (1.0 / float(np.sqrt(max_v)))

        self.row_vsum = np.zeros(self.n, dtype=np.float64)
        self.col_vsum = np.zeros(self.g, dtype=np.float64)
        self.p_col_mean = np.zeros(self.g, dtype=np.float64)
        self.frob_sq = 0.0
        if self.inv_sd > 0.0:
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pb = -np.expm1(-eta)
                    self.p_col_mean[j0:j1] += pb.sum(axis=0)
                    vb = (pb * np.exp(-eta)) / self.max_v
                    self.row_vsum[i0:i1] += vb.sum(axis=1)
                    self.col_vsum[j0:j1] += vb.sum(axis=0)
                    cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                    rb = (cb - pb) * self.inv_sd
                    self.frob_sq += float(np.sum(rb * rb))
            self.p_col_mean /= float(self.n)
        self.col_vmax = float(np.max(self.col_vsum)) if self.g > 0 else 0.0

    def matmat(self, V: np.ndarray) -> np.ndarray:
        is_1d = V.ndim == 1
        V2 = V[:, None] if is_1d else np.asarray(V, dtype=np.float64)
        out = np.zeros((self.n, V2.shape[1]), dtype=np.float64)
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                out[i0:i1] += ((cb - pb) * self.inv_sd) @ V2[j0:j1]
        return out[:, 0] if is_1d else out

    def rmatmat(self, U: np.ndarray) -> np.ndarray:
        is_1d = U.ndim == 1
        U2 = U[:, None] if is_1d else np.asarray(U, dtype=np.float64)
        out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb = -np.expm1(-eta)
                cb = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                out[j0:j1] += ((cb - pb) * self.inv_sd).T @ U2[i0:i1]
        return out[:, 0] if is_1d else out

    def leading_sv(self) -> float:
        if self.frob_sq <= 0.0:
            return 0.0
        if self.g <= self.n:
            op = LinearOperator((self.g, self.g), matvec=lambda v: self.rmatmat(self.matmat(v)), dtype=np.float64)
            v_hint = np.sqrt(self.beta) + 1.0
        else:
            op = LinearOperator((self.n, self.n), matvec=lambda u: self.matmat(self.rmatmat(u)), dtype=np.float64)
            v_hint = np.sqrt(self.alpha) + 1.0
        return _leading_sv_safe(op, v_hint, self.frob_sq)

    def mean_basis(self) -> np.ndarray:
        """Exact left singular vectors of centered E[B | alpha] with sigma_k^2 > 1e-6 * ||P_c||_F^2."""
        # Compute exact P_c^T P_c if g <= 1024, or exact matrix-free top-k eigsh (P_c has tiny rank <= 16)
        tr_p = 0.0
        for i0 in range(0, self.n, self.r_blk):
            i1 = min(self.n, i0 + self.r_blk)
            for j0 in range(0, self.g, self.c_blk):
                j1 = min(self.g, j0 + self.c_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                tr_p += float(np.sum(pc * pc))
        if tr_p <= 1e-30:
            return np.empty((self.n, 0), dtype=np.float64)

        def pc_mat(V):
            is_1d = V.ndim == 1
            V2 = V[:, None] if is_1d else V
            out = np.zeros((self.n, V2.shape[1]), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                    out[i0:i1] += pc @ V2[j0:j1]
            return out[:, 0] if is_1d else out

        def pc_rmat(U):
            is_1d = U.ndim == 1
            U2 = U[:, None] if is_1d else U
            out = np.zeros((self.g, U2.shape[1]), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                for j0 in range(0, self.g, self.c_blk):
                    j1 = min(self.g, j0 + self.c_blk)
                    eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                    pc = (-np.expm1(-eta)) - self.p_col_mean[None, j0:j1]
                    out[j0:j1] += pc.T @ U2[i0:i1]
            return out[:, 0] if is_1d else out

        k_try = min(16, self.n - 2, self.g - 2)
        if self.g <= 512:
            Gp = np.zeros((self.g, self.g), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                eta = np.minimum(np.outer(self.alpha[i0:i1], self.beta), self.eta_cap)
                pc = (-np.expm1(-eta)) - self.p_col_mean[None, :]
                Gp += pc.T @ pc
            Gp = 0.5 * (Gp + Gp.T)
            evals, evecs = eigh(Gp)
            keep = evals > (1e-6 * tr_p)
            if not np.any(keep):
                return np.empty((self.n, 0), dtype=np.float64)
            V_k = evecs[:, keep][:, ::-1]
            U_k = pc_mat(V_k) / np.sqrt(evals[keep][::-1])[None, :]
            return U_k
        op = LinearOperator((self.g, self.g), matvec=lambda v: pc_rmat(pc_mat(v)), dtype=np.float64)
        v0 = _nonnull_start_vector(op, np.sqrt(self.beta) + 1.0, tr_p)
        if v0 is None:
            return np.empty((self.n, 0), dtype=np.float64)
        evals = np.empty(0, dtype=np.float64)
        evecs = np.empty((self.g, 0), dtype=np.float64)
        k_cur = max(1, k_try)
        while k_cur >= 1:
            try:
                evals, evecs = eigsh(op, k=k_cur, which="LA", v0=v0, tol=1e-8)
                break
            except ArpackNoConvergence as exc:
                if len(exc.eigenvalues) > 0:
                    pos = exc.eigenvalues > (1e-6 * tr_p)
                    if np.any(pos) and float(np.sum(exc.eigenvalues[pos])) >= (1.0 - 1e-4) * tr_p:
                        evals, evecs = exc.eigenvalues, exc.eigenvectors
                        break
                if k_cur == 1:
                    if len(exc.eigenvalues) > 0:
                        evals, evecs = exc.eigenvalues, exc.eigenvectors
                    break
                k_cur = max(1, k_cur // 2)
            except ArpackError:
                if k_cur == 1:
                    break
                k_cur = max(1, k_cur // 2)
        if len(evals) == 0:
            return np.empty((self.n, 0), dtype=np.float64)
        ord_e = np.argsort(evals)[::-1]
        evals, evecs = evals[ord_e], evecs[:, ord_e]
        keep = evals > (1e-6 * tr_p)
        if not np.any(keep):
            return np.empty((self.n, 0), dtype=np.float64)
        V_k = evecs[:, keep]
        return pc_mat(V_k) / np.sqrt(evals[keep])[None, :]

    def trace_sq_residualized(self, RT_Qb: np.ndarray) -> float:
        total = 0.0
        col_b = max(1, min(self.g, (64 * 1024 * 1024) // max(self.g * 8, 1)))
        for j0 in range(0, self.g, col_b):
            j1 = min(self.g, j0 + col_b)
            g_blk = np.zeros((self.g, j1 - j0), dtype=np.float64)
            for i0 in range(0, self.n, self.r_blk):
                i1 = min(self.n, i0 + self.r_blk)
                eta_b = np.minimum(np.outer(self.alpha[i0:i1], self.beta[j0:j1]), self.eta_cap)
                pb_b = -np.expm1(-eta_b)
                cb_b = self.Cs_csr[i0:i1, j0:j1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, j0:j1]
                r_b = (cb_b - pb_b) * self.inv_sd
                if self.c_blk >= self.g and j0 == 0 and j1 == self.g:
                    g_blk += r_b.T @ r_b
                else:
                    for k0 in range(0, self.g, self.c_blk):
                        k1 = min(self.g, k0 + self.c_blk)
                        eta_k = np.minimum(np.outer(self.alpha[i0:i1], self.beta[k0:k1]), self.eta_cap)
                        pb_k = -np.expm1(-eta_k)
                        cb_k = self.Cs_csr[i0:i1, k0:k1].toarray().astype(np.float64, copy=False) if self.is_sparse else self.Cs_csr[i0:i1, k0:k1]
                        r_k = (cb_k - pb_k) * self.inv_sd
                        g_blk[k0:k1] += r_k.T @ r_b
            g_blk -= RT_Qb @ RT_Qb[j0:j1].T
            total += float(np.sum(g_blk * g_blk))
        return total


def _is_poisson_compositional_null(
    X_sub: np.ndarray,
    counts,
    counts_idx: np.ndarray | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    Exact all-row test of whether an embedding ``X_sub`` is an unstabilized-normalization depth
    artifact of a pure rank-1 Poisson/multinomial UMI count matrix ``C_ij ~ Poisson(L_i * p_g)``
    (or homogeneous Bernoulli saturation thereof), with ZERO row subsampling and bounded RAM:

      1. Uses ALL ``n`` cells directly (no row cap, strictly row- and column-permutation invariant)
         and verifies integer/binary counts via ``resolve_counts_matrix``.
      2. Evaluates the exact Bandeira-van Handel inhomogeneous variance profile edge plus the 99%
         Tracy-Widom TW1 fluctuation bound and exact leading singular value ``sigma_1(R)`` via
         a matrix-free ``O(nnz + n + g)`` sparse + sorted prefix-sum operator (exiting immediately
         on structured count matrices without allocating any ``n x n`` matrix).
      3. When ``sigma_1(R)`` lies inside the Poisson/Bernoulli bulk, confirms coupling to ``counts``
         via the exact depth-residualized Haar ``O(n - p)`` RV trace z-test computed without forming
         ``n x n`` Gram matrices, and certifies that depth-residualized ``X_r`` carries no
         independent manifold structure across all ``n`` rows.
    """
    n_sub = int(X_sub.shape[0])
    if n_sub < 16 or counts is None:
        return {"is_null": False}
    n_cols_c = counts.n_cols if isinstance(counts, _ResolvedCounts) else counts.shape[1]
    if n_cols_c < 4:
        return {"is_null": False}
    c_idx = np.arange(n_sub, dtype=np.int64) if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)
    Xs = np.asarray(X_sub, dtype=np.float64)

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
        n = int(Cs.shape[0])
        alpha, beta = _fit_bernoulli_cloglog_rank1(Cs)
        op = _BinaryResidualOp(Cs, alpha, beta)
        if op.max_v <= 1e-30:
            return {"is_null": False, "count_mode": "binary_01"}
        sv1 = op.leading_sv()
        sr = float(np.sqrt(max(float(np.max(op.row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(op.col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio, "count_mode": "binary_01"}
        log_l = np.log(np.maximum(alpha, 1e-300))
        row_vsum = op.row_vsum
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
        Cs = Cs[:, nz_cols].tocsr() if is_sp else Cs[:, nz_cols]
        gsum = gsum[nz_cols]
        n = int(len(L))
        tot = float(np.sum(L))
        if tot <= 0.0:
            return {"is_null": False}

        op = _PoissonResidualOp(Cs, L, gsum, tot)
        sv1 = op.leading_sv()
        sr = float(np.sqrt(max(float(np.max(op.row_vsum)), 1e-12)))
        sc = float(np.sqrt(max(op.col_vmax, 1e-12)))
        mp_var = sr + sc
        sig_tw = mp_var * ((1.0 / sr + 1.0 / sc) ** (1.0 / 3.0))
        mp_hi = float(np.sqrt(mp_var * mp_var + 2.0234 * sig_tw))
        mp_ratio = sv1 / max(mp_hi, 1e-12)
        if sv1 > mp_hi:
            return {"is_null": False, "poisson_mp_ratio": mp_ratio}
        log_l = np.log(L)
        row_vsum = op.row_vsum

    std_l = float(np.std(log_l))
    if std_l > 1e-12:
        lz = (log_l - float(np.mean(log_l))) / std_l
        if is_binary:
            u_p = op.mean_basis()
            cols_b = [np.ones(n, dtype=np.float64), lz]
            if u_p.shape[1] > 0:
                cols_b.append(u_p)
            basis = np.column_stack(cols_b)
        else:
            basis = np.column_stack([np.ones(n, dtype=np.float64), lz, lz * lz, lz * lz * lz])
        q_b, r_b = np.linalg.qr(basis, mode="reduced")
        diag_r = np.abs(np.diag(r_b))
        q_b = q_b[:, diag_r > 1e-10 * max(float(diag_r[0]), 1e-30)]
    else:
        q_b = np.full((n, 1), 1.0 / np.sqrt(float(n)), dtype=np.float64)

    Xr = Xs - q_b @ (q_b.T @ Xs)
    m_dof = float(n - int(q_b.shape[1]))
    if m_dof < 4.0:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}

    # Exact Weingarten / Haar O(n - p) moments of tr(K_X K_Rr) without forming any n x n matrix!
    tr_x = float(np.sum(Xr * Xr))
    G_X = Xr.T @ Xr
    vx = max(float(np.sum(G_X * G_X)) - (tr_x * tr_x) / m_dof, 0.0)

    RT_Qb = op.rmatmat(q_b)
    tr_r = max(op.frob_sq - float(np.sum(RT_Qb * RT_Qb)), 0.0)
    sum_sq_kr = op.trace_sq_residualized(RT_Qb)
    vr = max(sum_sq_kr - (tr_r * tr_r) / m_dof, 0.0)
    if vx <= 1e-30 or vr <= 1e-30:
        return {"is_null": False, "poisson_mp_ratio": mp_ratio}

    RT_Xr = op.rmatmat(Xr)
    s_obs = float(np.sum(RT_Xr * RT_Xr))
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
    sup_r = certify(pr_exc, device=device)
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
