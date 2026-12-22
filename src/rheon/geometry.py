"""
Canonical mesoscopic geometry engine for Rheon.

Provides O(N * M) streaming CPU and CUDA primitives with zero tuning knobs:
- Chunked sparse/backed-safe float64 centering + RMS scale normalization
- Self-consistent iterative Gavish-Donoho (2014/2017) + exact Marchenko-Pastur lower-edge bulk check
- Canonical cell ordering for exact row-permutation invariance
- TWO-NN Pareto MLE intrinsic dimension estimation
- Two-stage O(1)-RAM streaming tail-residual pivoted-Cholesky landmark covering + per-component refinement
- Berry-Harlim (2016) local bandwidths, chi^2_d tangent balls, and mutual Cech witness-nerve component merging
- Lazy Coifman-Lafon (alpha = 1) Laplace-Beltrami operator with enforced spectral tail bound
- Universal static-null abstention (Schwarz BIC Gaussianity + Gauss-Weierstrass local sphericity)
"""
from __future__ import annotations
import math
import os
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.special import digamma
from scipy.stats import norm

from .drivers import _ResolvedCounts, resolve_counts_matrix

_DENSE_EIGH_MAX = 400

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda" and not (_HAS_TORCH and torch.cuda.is_available()):
        raise RuntimeError("device='cuda' requested but PyTorch CUDA is not available.")
    return device


def _read_rows_dense(X, idx_or_slice, dtype=np.float64) -> np.ndarray:
    """Memory-safe row extractor supporting dense arrays, scipy.sparse matrices, and backed h5py/AnnData datasets."""
    if isinstance(idx_or_slice, slice):
        blk = X[idx_or_slice]
        return blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    idx = np.asarray(idx_or_slice, dtype=np.int64)
    if sp.issparse(X) or isinstance(X, np.ndarray):
        blk = X[idx]
        return blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    # Backed h5py / zarr datasets require strictly sorted unique indices for fancy indexing
    order = np.argsort(idx)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(idx))
    s_idx = idx[order]
    uniq_idx, u_inv = np.unique(s_idx, return_inverse=True)
    blk = X[uniq_idx]
    arr = blk.toarray().astype(dtype, copy=False) if sp.issparse(blk) else np.asarray(blk, dtype=dtype)
    return arr[u_inv][inv]


def _sparse_col_sum_f64(blk, D: int) -> np.ndarray:
    """Exact float64 sparse column sum across SciPy versions (avoids float32 reduction on scipy <= 1.16)."""
    if getattr(blk, "format", None) == "csr":
        return np.bincount(
            blk.indices,
            weights=np.asarray(blk.data, dtype=np.float64),
            minlength=D,
        ).reshape(1, D)
    coo = blk.tocoo()
    return np.bincount(
        coo.col,
        weights=np.asarray(coo.data, dtype=np.float64),
        minlength=D,
    ).reshape(1, D)


def _canonical_norm_subsample(
    X,
    row_idx: np.ndarray | None = None,
    max_rows: int = 16384,
    mean: np.ndarray | None = None,
    rank_seed: int | None = None,
) -> np.ndarray:
    """
    Streaming byte-budgeted row-permutation-, orthogonal-rotation-, and scale-invariant
    deterministic subsample of `max_rows` indices via centered squared-norm ranks.
    Uses mid-stratum quantiles by default, or a fixed-seed deterministic subset of
    norm ranks when `rank_seed` is provided (avoiding 1-D lattice bias in TWO-NN).
    """
    N_tot = X.shape[0] if row_idx is None else len(row_idx)
    D = X.shape[1]
    if N_tot <= max_rows:
        return np.arange(N_tot, dtype=np.int64) if row_idx is None else np.asarray(row_idx, dtype=np.int64)

    # Cap dense chunk working set at ~128 MB regardless of feature dimension D
    chunk = max(1024, min(65536, int(16_000_000 // max(D, 1))))

    if mean is None:
        mean = np.zeros((1, D), dtype=np.float64)
        for s0 in range(0, N_tot, chunk):
            s1 = min(N_tot, s0 + chunk)
            if row_idx is None:
                blk = X[s0:s1]
                if sp.issparse(blk):
                    mean += _sparse_col_sum_f64(blk, D)
                else:
                    mean += np.asarray(blk, dtype=np.float64).sum(axis=0, keepdims=True)
            else:
                xb = _read_rows_dense(X, row_idx[s0:s1], dtype=np.float64)
                mean += xb.sum(axis=0, keepdims=True)
        mean /= float(N_tot)

    norms = np.empty(N_tot, dtype=np.float64)
    for s0 in range(0, N_tot, chunk):
        s1 = min(N_tot, s0 + chunk)
        sel = slice(s0, s1) if row_idx is None else row_idx[s0:s1]
        xb = _read_rows_dense(X, sel, dtype=np.float64) - mean
        norms[s0:s1] = np.einsum("ij,ij->i", xb, xb)
    order_n = np.argsort(norms, kind="mergesort")
    if rank_seed is None:
        step_idx = ((np.arange(max_rows, dtype=np.int64) * N_tot) + (N_tot // 2)) // max_rows
    else:
        step_idx = np.random.default_rng(rank_seed).choice(N_tot, size=max_rows, replace=False)
    loc = order_n[step_idx]
    return loc if row_idx is None else np.asarray(row_idx, dtype=np.int64)[loc]


def _canonical_cell_order(X_proj: np.ndarray) -> np.ndarray:
    """
    Deterministic O(N log N) canonical cell ordering that is strictly invariant to BOTH
    cell-row permutations AND ambient orthogonal rotations: sorts by quantized squared norm
    ||x_i||^2 (exact orthogonal invariant) with skewness-canonical projected coords and exact
    float64 tiebreakers so bin collisions never fall back to raw input row indices.
    """
    X64 = np.asarray(X_proj, dtype=np.float64)
    r2 = np.einsum("ij,ij->i", X64, X64)
    k_cols = min(X64.shape[1], 3)
    keys = [X64[:, j] for j in range(k_cols - 1, -1, -1)]
    keys.append(r2)
    keys.extend(np.round(X64[:, j] * 1e4).astype(np.int64) for j in range(k_cols - 1, -1, -1))
    keys.append(np.round(r2 * 1e4).astype(np.int64))
    ord_c = np.lexsort(keys)
    # Apply a fixed deterministic permutation so the canonical order is spatially uncorrelated,
    # avoiding radial stratification bias in bounded-pool subsampling while remaining invariant
    # to arbitrary cell-row permutations and orthogonal rotations.
    return ord_c[np.random.default_rng(137913).permutation(len(ord_c))]


def gavish_donoho_omega(beta: float) -> float:
    """Published cubic approximation to the Gavish-Donoho (2014) optimal hard threshold omega(beta)."""
    b = float(np.clip(beta, 1e-6, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def marchenko_pastur_quantile(beta: float, u: float) -> float:
    """Exact Marchenko-Pastur bulk quantile Q_{MP(beta)}(u) via analytical CDF inversion."""
    b = float(np.clip(beta, 1e-8, 1.0))
    uq = float(np.clip(u, 1e-12, 1.0 - 1e-12))
    r = float(np.sqrt(b))
    if b < 1e-7:
        t_s = float(brentq(lambda t: t - np.sin(t) - np.pi * uq, 0.0, np.pi, xtol=1e-10))
        return float(1.0 + b - 2.0 * r * np.cos(t_s))

    def _cdf_residual(t: float) -> float:
        # Substitution x = 1 + b - 2*r*cos(t) maps [lam_minus, lam_plus] onto [0, pi].
        a = np.arctan2((1.0 + r) * np.sin(0.5 * t), (1.0 - r) * np.cos(0.5 * t))
        return float((1.0 + b) * t + 2.0 * r * np.sin(t) - 2.0 * (1.0 - b) * a - 2.0 * np.pi * b * uq)

    t_q = float(brentq(_cdf_residual, 0.0, np.pi, xtol=1e-10))
    return float(1.0 + b - 2.0 * r * np.cos(t_q))


def marchenko_pastur_median_approx(beta: float) -> float:
    """Marchenko-Pastur bulk median mu_beta via exact analytical CDF inversion."""
    return marchenko_pastur_quantile(beta, 0.5)


def _gavish_donoho_y_star(beta: float) -> float:
    """Exact Gavish-Donoho (2014) optimal Frobenius hard threshold in known-noise MP units."""
    b = float(np.clip(beta, 1e-8, 1.0))
    return float(np.sqrt(2.0 * (b + 1.0) + 8.0 * b / (b + 1.0 + np.sqrt(b * b + 14.0 * b + 1.0))))


def gavish_donoho_denoise(
    X,
    max_rows: int = 16384,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    Self-consistent iterative Gavish-Donoho (2014/2017) Marchenko-Pastur optimal Frobenius
    singular-value shrinkage with exact MP lower-edge bulk check, chunked sparse/backed-safe
    float64 centering, and internal RMS scale normalization.

    - Prevents silent signal truncation on pre-truncated all-signal latents (e.g., scVI-10,
      Harmony, LSI, or low-PC slices where no Marchenko-Pastur noise tail exists).
    - Canonicalizes column signs of V_r for permutation and numerical stability.
    - Returns dict with ``r_gd`` (retained subspace rank ``V_r.shape[1]``), ``r_mp``
      (raw Marchenko-Pastur spike count above ``tau_gd``), ``r_subspace``, and ``rank_branch``
      naming the rank-estimation branch that produced the retained rank.
    """
    N, D = X.shape
    mean = np.zeros((1, D), dtype=np.float64)
    chunk = max(1024, min(65536, int(16_000_000 // max(D, 1))))
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        blk = X[s0:s1]
        if sp.issparse(blk):
            mean += _sparse_col_sum_f64(blk, D)
        else:
            mean += np.asarray(blk, dtype=np.float64).sum(axis=0, keepdims=True)
    mean /= max(N, 1)

    sub_idx_gd = None
    if N > max_rows:
        # Row-permutation-invariant deterministic subsample via cell-norm quantile ordering
        sub_idx_gd = _canonical_norm_subsample(X, None, max_rows=max_rows, mean=mean)
        Xs_raw = _read_rows_dense(X, sub_idx_gd, dtype=np.float64) - mean
    else:
        Xs_raw = _read_rows_dense(X, slice(0, N), dtype=np.float64) - mean

    rms_scale = float(np.sqrt(np.mean(np.sum(Xs_raw * Xs_raw, axis=1))))
    mean_norm = float(np.linalg.norm(mean))
    if not np.isfinite(rms_scale) or rms_scale <= 1e-11 * max(1.0, mean_norm):
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": 0.0, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": np.zeros(min(N, D)), "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0, "rank_branch": "degenerate_zero",
        }

    Xs = Xs_raw / rms_scale
    m, n = Xs.shape
    if m >= n:
        G = Xs.T @ Xs
        evals, V = eigh(G)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        V = V[:, order]
        s = np.sqrt(evals)
    else:
        _, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        V = Vt.T

    # Canonicalize singular-vector signs via rotation- & row-permutation-invariant odd moments
    # of projected coordinates U_s = Xs @ V (skewness sum(u^3), fallback to norm-weighted moment)!
    if V.size > 0:
        U_s = Xs @ V
        m3 = np.sum(U_s ** 3, axis=0)
        r2_xs = np.sum(Xs * Xs, axis=1)
        m1r = r2_xs @ U_s
        sgn = np.where(np.abs(m3) > 1e-9 * (np.sum(np.abs(U_s) ** 3, axis=0) + 1e-12), np.sign(m3), np.sign(m1r))
        sgn[sgn == 0.0] = 1.0
        V = V * sgn[None, :]

    s_top = float(s[0]) if len(s) > 0 else 0.0
    if s_top <= 0.0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0, "rank_branch": "degenerate_zero",
        }

    # Restrict to the nonzero-variance support subspace (zero-column padding isometry)
    nz_mask = s > 1e-12 * s_top
    s_nz = s[nz_mask]
    r_nz = int(len(s_nz))
    if r_nz == 0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0, "rank_branch": "degenerate_zero",
        }

    # Self-consistent Marchenko-Pastur bulk isolation (Gavish-Donoho / Kritchman-Nadler)
    r_gd = 0
    rank_branch = "pass1"
    mp_scale_override = None
    tau_gd = 0.0
    sigma_mp = 0.0
    beta0 = float(min(m, r_nz)) / float(max(m, r_nz))
    s_med0 = float(np.median(s_nz))
    omega0 = gavish_donoho_omega(beta0)
    mu0 = marchenko_pastur_median_approx(beta0)
    n_big0 = float(max(m, r_nz))
    beta_final = beta0
    n_big_final = n_big0
    sigma_mp = float(s_med0 / (np.sqrt(n_big0 * mu0) + 1e-12))
    tau_gd = float(omega0 * s_med0)
    r_gd = int(np.sum(s_nz > tau_gd))
    r0_init = r_gd
    if r0_init > 0 and (r_nz - r0_init) >= 2:
        q0_t = r_nz - r0_init
        beta_final = float(min(m, q0_t)) / float(max(m, q0_t))
        n_big_final = float(max(m, q0_t))
        mu0_t = marchenko_pastur_median_approx(beta_final)
        sigma_mp = float(np.median(s_nz[r0_init:]) / (np.sqrt(n_big_final * mu0_t) + 1e-12))
    sigma_mp2 = float(sigma_mp ** 2)
    sigma_entry2 = sigma_mp2

    # Unconditional inverse truncated Marchenko-Pastur fixed point with exact TW1 lower-edge check.
    # When fitted ambient width g_hat == r_nz, reduces to untruncated Kritchman-Nadler MP (with m - 1 degrees of freedom).
    n_dof = float(m - 1)
    if n_dof >= 2.0 and r_nz >= 2:
        r_cur = r0_init
        seen_r: set[int] = set()
        converged_mp = False
        g_hat = float(r_nz)
        b_eff = beta_final
        mu_mid_eff = marchenko_pastur_quantile(beta_final, 0.5)
        s_med_eff = s_med0
        tau_eff = tau_gd
        n_big_eff = max(float(m), float(r_nz))
        lg_lo = float(np.log(float(r_nz)))
        lg_hi = float(np.log(max(float(r_nz), n_dof) * 1e4))
        for _ in range(r_nz + 1):
            if r_cur in seen_r:
                break
            seen_r.add(r_cur)
            q_t = r_nz - r_cur
            if q_t < 2:
                break
            s_tail_t = s_nz[r_cur:]
            s_med_eff = float(np.median(s_tail_t))
            obs_r = float(s_tail_t[-1]) / max(s_med_eff, 1e-12)

            def _pred_ratio(log_g: float) -> float:
                q_eff = max(float(np.exp(log_g)) - float(r_cur), float(q_t))
                k_tot = min(n_dof, q_eff)
                b_loc = k_tot / max(n_dof, q_eff)
                u_lo = max(1.0 - (float(q_t) - 0.5) / k_tot, 1e-4)
                u_mid = 1.0 - 0.5 * float(q_t) / k_tot
                return float(np.sqrt(marchenko_pastur_quantile(b_loc, u_lo) / marchenko_pastur_quantile(b_loc, u_mid)))

            if obs_r <= _pred_ratio(lg_lo):
                g_hat = float(r_nz)
            elif obs_r >= _pred_ratio(lg_hi):
                g_hat = float(np.exp(lg_hi))
            else:
                g_hat = float(np.exp(brentq(lambda lg: _pred_ratio(lg) - obs_r, lg_lo, lg_hi, xtol=1e-6)))

            q_eff = max(g_hat - float(r_cur), float(q_t))
            n_big_eff = max(float(m), q_eff + float(r_cur))
            k_tot = min(n_dof, q_eff)
            b_eff = k_tot / max(n_dof, q_eff)
            mu_mid_eff = marchenko_pastur_quantile(b_eff, 1.0 - 0.5 * float(q_t) / k_tot)
            tau_eff = float(s_med_eff * _gavish_donoho_y_star(b_eff) / np.sqrt(max(mu_mid_eff, 1e-12)))
            r_new = int(np.sum(s_nz > tau_eff))
            if r_new == r_cur:
                converged_mp = True
                break
            r_cur = r_new

        if converged_mp:
            q_fin = r_nz - r_cur
            if g_hat > float(r_nz):
                r_gd = r_cur
                tau_gd = tau_eff
                beta_final = b_eff
                n_big_final = n_big_eff
                sigma_mp = float(s_med_eff / np.sqrt(max(float(m) * min(mu_mid_eff, 1.0), 1e-12)))
                sigma_mp2 = float(sigma_mp ** 2)
                mp_scale_override = float(s_med_eff / np.sqrt(max(mu_mid_eff, 1e-12)))
                sigma_entry2 = float((mp_scale_override ** 2) / max(n_big_eff, 1e-12))
                rank_branch = "truncated_mp"
            else:
                n_big_q = float(max(m, q_fin))
                q_sm = float(min(m, q_fin))
                if n_big_q > q_sm:
                    sq_n = np.sqrt(max(n_big_q - 1.0, q_sm))
                    sq_q = np.sqrt(q_sm)
                    mu_m = ((sq_n - sq_q) ** 2) / n_big_q
                    sig_m = abs(np.sqrt(n_big_q) - sq_q) * (abs(1.0 / sq_q - 1.0 / np.sqrt(n_big_q)) ** (1.0 / 3.0)) / n_big_q
                    mp_lo_q = max(0.0, np.sqrt(max(mu_m - 2.0234 * sig_m, 0.0)) / np.sqrt(max(mu_mid_eff, 1e-12)))
                else:
                    mp_lo_q = 0.0
                if float(s_nz[-1] / max(s_med_eff, 1e-12)) >= mp_lo_q:
                    r_gd = r_cur
                    tau_gd = tau_eff
                    beta_final = b_eff
                    n_big_final = n_big_q
                    sigma_mp = float(s_med_eff / (np.sqrt(n_big_q * mu_mid_eff) + 1e-12))
                    sigma_mp2 = float(sigma_mp ** 2)
                    sigma_entry2 = sigma_mp2
                    rank_branch = "untruncated_mp_tw1"
                else:
                    r_gd = r0_init
                    rank_branch = "pass1_tw1_fallback"
        else:
            r_gd = r0_init
            rank_branch = "pass1_unconverged"
    if r_gd == 0:
        # Isotropic bulk (r_mp == 0): retain all r_nz support directions unshrunk
        # and let test_component_static_null govern abstention.
        V_r = V[:, :r_nz]
        shrink = np.ones(r_nz, dtype=np.float64)
        proj = V_r / rms_scale
        X_den = _project_linear_streaming(X, mean, proj, device=device)
        return {
            "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
            "V_extra": np.empty((D, 0), dtype=np.float64),
            "s": s, "r_gd": r_nz, "r_mp": 0, "r_subspace": r_nz,
            "sigma_mp2": 0.0, "sigma_entry2": 0.0, "tau_gd": float(tau_gd), "sub_idx": sub_idx_gd,
            "rank_branch": rank_branch,
        }

    y_denom = (mp_scale_override if mp_scale_override is not None else (np.sqrt(n_big_final) * sigma_mp)) + 1e-12
    y = s[:r_gd] / y_denom
    disc = np.maximum((y ** 2 - beta_final - 1.0) ** 2 - 4.0 * beta_final, 0.0)
    y_shrunk = np.sqrt(disc) / (y + 1e-12)
    shrink = np.clip(y_shrunk / (y + 1e-12), 0.0, 1.0)
    V_r = V[:, :r_gd]
    r_extra = min(r_nz, max(r_gd, 2))
    proj = V_r * (shrink / rms_scale)[None, :]
    X_den = _project_linear_streaming(X, mean, proj, device=device)
    return {
        "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
        "V_extra": V[:, r_gd:r_extra],
        "s": s, "r_gd": r_gd, "r_mp": r_gd, "r_subspace": r_gd,
        "sigma_mp2": sigma_mp2, "sigma_entry2": sigma_entry2,
        "tau_gd": float(tau_gd), "sub_idx": sub_idx_gd,
        "rank_branch": rank_branch,
    }


def _project_linear_streaming(
    X,
    mean: np.ndarray,
    proj: np.ndarray,
    device: str = "cpu",
    out_dtype=None,
) -> np.ndarray:
    """Streaming (X - mean) @ proj on CPU or CUDA with float64 centering before float32 cast (sparse/backed safe)."""
    N = X.shape[0]
    r = proj.shape[1]
    if out_dtype is None:
        out_dtype = np.float32 if N > 50000 else np.float64
    else:
        out_dtype = np.dtype(out_dtype).type
    out = np.empty((N, r), dtype=out_dtype)
    if device == "cuda" and _HAS_TORCH and N >= 16384:
        t_dtype = torch.float32 if out_dtype == np.float32 else torch.float64
        proj_t = torch.as_tensor(proj, dtype=t_dtype, device="cuda")
        chunk = 131072 if N > 50000 else 65536
        with torch.no_grad():
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                xb_c = (_read_rows_dense(X, slice(s0, s1), dtype=np.float64) - mean).astype(out_dtype, copy=False)
                yb = torch.as_tensor(xb_c, dtype=t_dtype, device="cuda") @ proj_t
                out[s0:s1] = yb.cpu().numpy().astype(out_dtype, copy=False)
        return out
    chunk = 65536
    p_cast = proj.astype(out_dtype)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xb_c = (_read_rows_dense(X, slice(s0, s1), dtype=np.float64) - mean).astype(out_dtype, copy=False)
        out[s0:s1] = xb_c @ p_cast
    return out


def twonn_intrinsic_dim(X: np.ndarray, max_pts: int = 16384, seed: int = 0) -> float:
    """TWO-NN Pareto MLE intrinsic dimension estimator (Facco et al., 2017) with bounded thread usage."""
    from sklearn.neighbors import NearestNeighbors

    N, D = X.shape
    if N < 4:
        return float(max(1, D))
    if N > max_pts:
        order_c = _canonical_cell_order(X)
        idx = order_c[np.linspace(0, N - 1, num=max_pts, dtype=np.int64)]
        Xs = X[idx]
    else:
        Xs = X
    n_threads = min(8, os.cpu_count() or 1)
    nn = NearestNeighbors(n_neighbors=3, algorithm="auto", n_jobs=n_threads)
    nn.fit(Xs)
    dists, _ = nn.kneighbors(Xs)
    r1 = dists[:, 1]
    r2 = dists[:, 2]
    valid = (r1 > 1e-12) & (r2 > r1)
    if valid.sum() < 4:
        return float(max(1, D))
    mu = r2[valid] / r1[valid]
    d_mle = 1.0 / max(float(np.mean(np.log(mu))), 1e-6)
    return float(np.clip(d_mle, 0.5, float(D)))


def _first_persistent_peak_1d(
    d_arr: np.ndarray,
    rel_prom_min: float = 0.25,
    d_min: float = 0.5,
) -> int:
    """
    Smallest-scale 1-D superlevel Morse persistent local maximum (Elder Rule on a 1-D path graph).
    Stops at the within-lineage scaling-dimension peak before any spurious inter-lineage Lambert-W
    phase-transition peak while remaining identical to argmax on unimodal curves (e.g. Gaussians).
    """
    n = len(d_arr)
    if n <= 2:
        return int(np.argmax(d_arr))
    min_f = float(np.min(d_arr))
    for i in range(n):
        val = float(d_arr[i])
        if val < d_min:
            continue
        if i > 0 and val < float(d_arr[i - 1]):
            continue
        if i < n - 1 and val <= float(d_arr[i + 1]):
            continue
        lh = -1
        for j in range(i - 1, -1, -1):
            if float(d_arr[j]) > val:
                lh = j
                break
        rh = -1
        for j in range(i + 1, n):
            if float(d_arr[j]) > val:
                rh = j
                break
        if lh == -1 and rh == -1:
            prom = val - min_f
        elif lh != -1 and rh != -1:
            prom = val - max(float(np.min(d_arr[lh:i])), float(np.min(d_arr[i + 1 : rh + 1])))
        elif lh != -1:
            prom = val - float(np.min(d_arr[lh:i]))
        else:
            prom = val - float(np.min(d_arr[i + 1 : rh + 1]))
        if prom / max(val - min_f, 1e-12) >= rel_prom_min:
            return i
    return int(np.argmax(d_arr))


_PILOT_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) * 0.5
_PILOT_MANTISSA_BITS = int(np.finfo(np.float64).nmant) + 1
_PILOT_MOMENT_BITS = math.ceil(math.sqrt(_PILOT_MANTISSA_BITS))
_PILOT_TINY = float(np.finfo(np.float64).tiny)
_PILOT_TILE_BYTES = 1 << 20


def _pilot_gamma(n: int) -> float:
    r = n * _PILOT_UNIT_ROUNDOFF
    return r / (1.0 - r) if r < 0.5 else math.inf


def _pilot_distance_grid(X_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    n_p = X_sub.shape[0]
    if n_p > 4096:
        idx_r = np.linspace(0, n_p - 1, num=4096, dtype=np.int64)
        X_ref = X_sub[idx_r]
    else:
        X_ref = X_sub
    n_r = X_ref.shape[0]
    idx_q = np.linspace(0, n_r - 1, num=min(n_r, 512), dtype=np.int64)
    D2 = cdist(X_ref[idx_q], X_ref, metric="sqeuclidean")
    D2_pos = np.where(D2 > 1e-12, D2, np.inf)
    nn1 = np.min(D2_pos, axis=1)
    nn1_fin = nn1[np.isfinite(nn1)]
    if len(nn1_fin) == 0:
        return D2, None
    lo_g = max(float(np.percentile(nn1_fin, 1.0)) / (8.0 * np.log(max(n_r, 2))), 1e-12)
    hi_g = max(float(np.median(D2)) * 2.0, lo_g * 10.0)
    return D2, np.geomspace(lo_g, hi_g, 96)


def _pilot_heat_means_native(D2: np.ndarray, grid_g: np.ndarray) -> np.ndarray:
    return np.array([float(np.mean(np.exp(-D2 / (4.0 * e)))) for e in grid_g])


def _pilot_log_slope(s_g: np.ndarray, grid_g: np.ndarray) -> np.ndarray:
    return 2.0 * np.gradient(np.log(s_g + 1e-300), np.log(grid_g))


def _pack_dyadic_heat_moments(
    D2: np.ndarray,
    bits: int = _PILOT_MOMENT_BITS,
    tile_bytes: int = _PILOT_TILE_BYTES,
) -> tuple[np.ndarray, np.ndarray, int, int, int] | None:
    d = np.ascontiguousarray(D2, dtype=np.float64).ravel()
    if d.size == 0 or bits <= 0 or bits >= 52 or tile_bytes <= 0:
        return None
    dmin_all = float(np.min(d))
    dmax = float(np.max(d))
    if (
        not (np.isfinite(dmin_all) and np.isfinite(dmax) and dmax < np.ldexp(1.0, 1023))
        or dmin_all < 0.0
    ):
        return None
    dmin = float(np.min(d, where=(d >= _PILOT_TINY), initial=np.inf))
    if not np.isfinite(dmin):
        return None
    k_order = math.ceil(_PILOT_MANTISSA_BITS / bits)
    shift = 52 - bits
    lo = int(np.float64(dmin).view(np.int64)) >> shift
    hi = int(np.float64(dmax).view(np.int64)) >> shift
    size = hi - lo + 1
    if size <= 0 or k_order * size > d.size:
        return None
    up = ((np.arange(lo, hi + 1, dtype=np.int64) + 1) << shift).view(np.float64)
    M = np.zeros((size, k_order), dtype=np.float64)
    code = d.view(np.int64)
    step = max(1, tile_bytes // 8)
    nz = 0
    fmax = 0.0
    for i in range(0, d.size, step):
        x = d[i : i + step]
        q = x >= _PILOT_TINY
        n_q = int(q.sum())
        nz += x.size - n_q
        if n_q == 0:
            continue
        xq = x[q]
        b = (code[i : i + step][q] >> shift) - lo
        v = up[b]
        f = (v - xq) / v
        fmax = max(fmax, float(f.max()))
        if float(f.min()) < 0.0:
            return None
        M[:, 0] += np.bincount(b, minlength=size)
        p = f.copy()
        for k in range(1, k_order):
            M[:, k] += np.bincount(b, weights=p, minlength=size)
            if k + 1 < k_order:
                p *= f
    if fmax > np.ldexp(1.0, -bits) or not np.isfinite(M).all():
        return None
    ok = M[:, 0] > 0.0
    M = M[ok]
    up = up[ok]
    if up.size == 0 or int(M[:, 0].sum()) + nz != d.size:
        return None
    n_tiles = (d.size + step - 1) // step
    return up, M, nz, k_order, n_tiles


def _eval_dyadic_heat_moments(
    D2: np.ndarray,
    grid_g: np.ndarray,
    bits: int = _PILOT_MOMENT_BITS,
    tile_bytes: int = _PILOT_TILE_BYTES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if grid_g.size < 2 or not np.isfinite(grid_g).all() or float(np.min(grid_g)) <= 0.0:
        return None
    T = 4.0 * grid_g
    if not np.isfinite(T).all() or float(np.min(T)) <= 0.0:
        return None
    inv_t_min = 1.0 / float(np.min(T))
    if not np.isfinite(inv_t_min):
        return None
    packed = _pack_dyadic_heat_moments(D2, bits=bits, tile_bytes=tile_bytes)
    if packed is None:
        return None
    up, M, nz, k_order, n_tiles = packed
    t_cut = -math.log(_PILOT_TINY) / (1.0 - np.ldexp(1.0, -bits))
    ng = int(grid_g.size)
    s = np.empty(ng, dtype=np.float64)
    chunk_g = max(1, tile_bytes // max(8 * int(up.size), 1))
    for g0 in range(0, ng, chunk_g):
        g1 = min(ng, g0 + chunk_g)
        zc = up[None, :] / T[g0:g1, None]
        if not np.isfinite(zc).all():
            return None
        np.minimum(zc, t_cut, out=zc)
        w = np.exp(-zc)
        h = w @ M[:, 0]
        tmp = np.empty_like(zc)
        for j in range(1, k_order):
            np.divide(zc, float(j), out=tmp)
            w *= tmp
            h += w @ M[:, j]
        s[g0:g1] = (h + nz) / D2.size
    if not np.isfinite(s).all() or float(np.min(s)) <= 0.0:
        return None
    max_bin = int(M[:, 0].max())
    rn = _pilot_gamma(D2.size + int(math.ceil(t_cut)) + 24)
    rf = _pilot_gamma(max_bin + int(up.size) + n_tiles + int(math.ceil(t_cut)) + 8 * k_order + 33)
    if not (np.isfinite(rn) and np.isfinite(rf)) or rf >= 1.0:
        return None
    abs_err = np.ldexp(1.0, -bits * k_order) + _PILOT_TINY * (1.0 + inv_t_min + 4.0)
    er = (((1.0 + rn) * rf / (1.0 - rf) + rn) * s + (1.0 + rn) * abs_err) * (1.0 + _pilot_gamma(16))
    u = er / s
    if not np.isfinite(u).all() or float(np.max(u)) >= 1.0:
        return None
    hh = np.diff(np.log(grid_g))
    if hh.size == 0 or not np.isfinite(hh).all() or np.any(hh <= 0.0):
        return None
    d_approx = _pilot_log_slope(s, grid_g)
    log_s = np.log(s + 1e-300)
    C = np.zeros((ng, ng), dtype=np.float64)
    C[0, :2] = 1.0 / hh[0]
    C[-1, -2:] = 1.0 / hh[-1]
    if ng > 2:
        ab = hh[:-1]
        bc = hh[1:]
        v = np.arange(1, ng - 1)
        C[v, v - 1] = bc / (ab * (ab + bc))
        C[v, v] = np.abs((bc - ab) / (ab * bc))
        C[v, v + 1] = ab / (bc * (ab + bc))
    err_d = 2.0 * (C @ (u / (1.0 - u) + _pilot_gamma(48) * (np.abs(log_s) + 1.0))) * (1.0 + _pilot_gamma(32))
    if not np.isfinite(err_d).all() or np.any(err_d <= 0.0):
        return None
    return s, d_approx, err_d


def _first_persistent_peak_1d_interval(
    mean_d: np.ndarray,
    err_d: np.ndarray,
    rel_prom_min: float = 0.25,
    d_min: float = 0.5,
) -> int | None:
    if (
        mean_d.size == 0
        or mean_d.shape != err_d.shape
        or not np.isfinite(mean_d).all()
        or not np.isfinite(err_d).all()
        or float(np.min(err_d)) < 0.0
    ):
        return None
    a = np.nextafter(mean_d - err_d, -np.inf)
    b = np.nextafter(mean_d + err_d, np.inf)
    n = int(mean_d.size)
    if n <= 2:
        j = int(np.argmax(mean_d))
        other_hi = max(float(np.max(b[:j], initial=-np.inf)), float(np.max(b[j + 1 :], initial=-np.inf)))
        return j if float(a[j]) > other_hi else None
    lo = float(np.min(a))
    hi = float(np.min(b))
    eps = float(np.finfo(np.float64).eps)
    rel_lo = rel_prom_min * (1.0 - 8.0 * eps) if rel_prom_min > 0.0 else rel_prom_min - 8.0 * eps
    rel_hi = rel_prom_min * (1.0 + 8.0 * eps) if rel_prom_min > 0.0 else rel_prom_min + 8.0 * eps
    for i in np.flatnonzero(b >= d_min):
        ii = int(i)
        if (ii > 0 and b[ii] < a[ii - 1]) or (ii + 1 < n and b[ii] <= a[ii + 1]):
            continue
        sure = (
            a[ii] >= d_min
            and (ii == 0 or a[ii] >= b[ii - 1])
            and (ii + 1 == n or a[ii] > b[ii + 1])
        )
        base_lo = lo
        base_hi = hi
        for side_lo, side_hi in ((a[:ii][::-1], b[:ii][::-1]), (a[ii + 1 :], b[ii + 1 :])):
            q = np.flatnonzero(side_hi > a[ii])
            p = np.flatnonzero(side_lo > b[ii])
            if q.size:
                base_hi = max(base_hi, float(np.min(side_hi[: int(q[0]) + 1])))
            if p.size:
                base_lo = max(base_lo, float(np.min(side_lo[: int(p[0]) + 1])))
        upper = (float(b[ii]) - base_lo) / max(float(a[ii]) - hi, 1e-12)
        if upper < rel_lo:
            continue
        lower = (float(a[ii]) - base_hi) / max(float(b[ii]) - lo, 1e-12)
        if sure and lower >= rel_hi:
            return ii
        return None
    j = int(np.argmax(mean_d))
    other_hi = max(float(np.max(b[:j], initial=-np.inf)), float(np.max(b[j + 1 :], initial=-np.inf)))
    return j if float(a[j]) > other_hi else None


def _berry_harlim_pilot(X_sub: np.ndarray, *, _use_moments: bool = True) -> tuple[float, float]:
    """
    Asymmetric self-included Berry-Harlim (2016) pilot on up to 512 x 4,096 canonical points
    with nn1-anchored lower bound and first persistent local maximum (eliminating inter-lineage
    Lambert-W phase-transition collapse while keeping single Gaussians unimodal).
    Uses a certified dyadic heat-moment contraction with exact native reread on the winning
    3-point stencil (bit-identical to the full native scan, falling back to native whenever
    the error box does not certify a unique peak).
    """
    rel_prom_min = 0.25
    d_min = 0.5
    D2, grid_g = _pilot_distance_grid(X_sub)
    if grid_g is None:
        return 1.0, 1.0
    ig = None
    s_cert = None
    if _use_moments:
        res = _eval_dyadic_heat_moments(D2, grid_g)
        if res is not None:
            s_cert, d_approx, err_d = res
            ig = _first_persistent_peak_1d_interval(
                d_approx, err_d, rel_prom_min=rel_prom_min, d_min=d_min
            )
    if ig is None:
        s_g = _pilot_heat_means_native(D2, grid_g)
        d_g = _pilot_log_slope(s_g, grid_g)
        ig = _first_persistent_peak_1d(d_g, rel_prom_min=rel_prom_min, d_min=d_min)
    else:
        stencil = np.arange(max(0, ig - 1), min(ig + 2, grid_g.size))
        s_g = s_cert.copy()
        s_g[stencil] = _pilot_heat_means_native(D2, grid_g[stencil])
        d_g = _pilot_log_slope(s_g, grid_g)
    return float(grid_g[ig]), max(float(d_g[ig]), d_min)


def _rpcholesky_on_pool(
    X_pool: np.ndarray,
    inv_4eps: float,
    noise_k_floor: float,
    max_add: int,
    existing_Z: np.ndarray | None = None,
    device: str = "cpu",
    use_float32: bool = False,
    check_step: int = 32,
) -> np.ndarray:
    """
    Deterministic uncovered-mass greedy pivoted Cholesky on a bounded pool X_pool:
      Estimates uncovered kernel mass r_i = (n_p / n_ref) * sum_{j in R} (K - F F^T)_{ij} over a
      canonical radial-quantile reference grid R (|R| <= 2048) in O(n_p) time and O(n_p) memory,
      updating r <- r - ((n_p / n_ref) * sum_{j in R} f_j) * f in O(n_p) per pivot. At each step,
      selects the pivot maximizing max(r_i, 0) * diag_res_i (zero RNG calls, 0.0 seed variance,
      CPU == CUDA parity, and <= 3e-13 permutation/rotation/scale invariance on float64 N <= 50k;
      float32 tolerance applies on the N > 50k megascale pool).
    """
    n_p = X_pool.shape[0]
    cap_add = min(max_add, n_p)
    if n_p == 0 or cap_add <= 0:
        return np.empty(0, dtype=np.int64)
    n_ex = 0 if existing_Z is None else existing_Z.shape[0]

    def _should_stop(m_added: int, mean_res: float, chosen_slice: np.ndarray, prev_deff: float, prev_m: int) -> tuple[bool, float]:
        if existing_Z is not None and n_ex > 0:
            Z_cur = np.vstack([existing_Z.astype(np.float64), X_pool[chosen_slice].astype(np.float64)])
        else:
            Z_cur = X_pool[chosen_slice].astype(np.float64)
        D2_cur = cdist(Z_cur, Z_cur, metric="sqeuclidean")
        evals = np.maximum(np.linalg.eigvalsh(np.exp(-D2_cur * inv_4eps)), 0.0)
        m_tot = len(Z_cur)
        lam_reg = max(1e-3, noise_k_floor * float(m_tot) * 0.05)
        deff = float(np.sum(evals / (evals + lam_reg)))
        delta_deff = deff - prev_deff
        dm = max(1, m_added - prev_m)
        if (
            prev_m > 0
            and mean_res <= max(noise_k_floor, 1e-2)
            and (delta_deff / dm < 1.0 / np.sqrt(max(deff, 1.0)))
        ):
            return True, deff
        return False, deff

    F_init_np = None
    if existing_Z is not None and n_ex > 0:
        Ze = existing_Z.astype(np.float64)
        D2_zz = cdist(Ze, Ze, metric="sqeuclidean")
        K_zz = np.exp(-D2_zz * inv_4eps) + 1e-6 * np.eye(n_ex)
        L_zz = np.linalg.cholesky(K_zz)
        Xp64 = X_pool.astype(np.float64)
        D2_pz = cdist(Xp64, Ze, metric="sqeuclidean")
        K_pz = np.exp(-D2_pz * inv_4eps)
        F_init_np = np.linalg.solve(L_zz, K_pz.T).T

    piv_min = 1e-4 if use_float32 else 1e-8
    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if use_float32 else torch.float64
            X_t = torch.as_tensor(X_pool, dtype=t_dtype, device="cuda")
            x_norm2 = (X_t * X_t).sum(dim=1)
            X64_ref = np.asarray(X_pool, dtype=np.float64)
            n_ref = min(n_p, 2048)
            r2_ref = np.sum((X64_ref - np.mean(X64_ref, axis=0, keepdims=True)) ** 2, axis=1)
            ref_idx = np.argsort(r2_ref, kind="mergesort")[np.linspace(0, n_p - 1, n_ref, dtype=np.int64)]
            ref_scale = float(n_p) / float(n_ref)
            ref_t = torch.as_tensor(ref_idx, dtype=torch.long, device="cuda")
            X_ref_t = X_t[ref_t]
            ref_n2_t = x_norm2[ref_t]
            r_mass = torch.zeros(n_p, dtype=torch.float64, device="cuda")
            for s0 in range(0, n_p, 4096):
                s1 = min(n_p, s0 + 4096)
                d2b = torch.clamp(x_norm2[s0:s1, None] + ref_n2_t[None, :] - 2.0 * (X_t[s0:s1] @ X_ref_t.T), min=0.0)
                r_mass[s0:s1] = torch.exp(-d2b * float(inv_4eps)).sum(dim=1).to(torch.float64) * ref_scale
            F = torch.empty((n_p, n_ex + cap_add), dtype=t_dtype, device="cuda")
            if F_init_np is not None:
                Fi_t = torch.as_tensor(F_init_np, dtype=t_dtype, device="cuda")
                F[:, :n_ex] = Fi_t
                diag_res = torch.clamp(1.0 - (Fi_t * Fi_t).sum(dim=1), min=0.0)
                Fi64 = Fi_t.to(torch.float64)
                r_mass = r_mass - Fi64 @ (Fi64[ref_t].sum(dim=0) * ref_scale)
            else:
                diag_res = torch.ones(n_p, dtype=t_dtype, device="cuda")
            chosen = np.empty(cap_add, dtype=np.int64)
            m_add = 0
            m_col = n_ex
            next_check = 64
            prev_deff = 0.0
            prev_m = 0
            while m_add < cap_add:
                dr64 = diag_res.to(torch.float64)
                valid = dr64 > piv_min
                if not bool(valid.any().item()):
                    break
                gain = torch.where(valid, torch.clamp(r_mass, min=0.0) * dr64, torch.full_like(r_mass, -1.0))
                idx_j = int(torch.argmax(gain).item())
                if float(gain[idx_j].item()) <= 1e-12:
                    break
                piv_pt = X_t[idx_j]
                d2_col = torch.clamp(x_norm2 + x_norm2[idx_j] - 2.0 * (X_t @ piv_pt), min=0.0)
                col = torch.exp(-d2_col * float(inv_4eps))
                if m_col > 0:
                    col = col - F[:, :m_col] @ F[idx_j, :m_col]
                piv = float(col[idx_j].item())
                if piv <= piv_min:
                    diag_res[idx_j] = 0.0
                    continue
                f_col = col / float(np.sqrt(piv))
                F[:, m_col] = f_col
                diag_res = torch.clamp(diag_res - f_col * f_col, min=0.0)
                diag_res[idx_j] = 0.0
                fc64 = f_col.to(torch.float64)
                r_mass = r_mass - (fc64[ref_t].sum() * ref_scale) * fc64
                chosen[m_add] = idx_j
                m_add += 1
                m_col += 1
                if m_add >= next_check:
                    mean_res = float(diag_res.mean().item())
                    stop, prev_deff = _should_stop(m_add, mean_res, chosen[:m_add], prev_deff, prev_m)
                    prev_m = m_add
                    if stop:
                        break
                    next_check = min(cap_add, max(m_add + check_step, int(m_add * 1.25)))
            del X_t, x_norm2, ref_t, X_ref_t, ref_n2_t, r_mass, diag_res, F
            torch.cuda.empty_cache()
        return chosen[:m_add]

    np_dtype = np.float32 if use_float32 else np.float64
    X_w = np.ascontiguousarray(X_pool, dtype=np_dtype)
    x_norm2 = np.sum(X_w * X_w, axis=1)
    X64_ref = np.asarray(X_pool, dtype=np.float64)
    n_ref = min(n_p, 2048)
    r2_ref = np.sum((X64_ref - np.mean(X64_ref, axis=0, keepdims=True)) ** 2, axis=1)
    ref_idx = np.argsort(r2_ref, kind="mergesort")[np.linspace(0, n_p - 1, n_ref, dtype=np.int64)]
    ref_scale = float(n_p) / float(n_ref)
    X_ref = X_w[ref_idx]
    ref_n2 = x_norm2[ref_idx]
    r_mass = np.zeros(n_p, dtype=np.float64)
    for s0 in range(0, n_p, 4096):
        s1 = min(n_p, s0 + 4096)
        d2b = np.maximum(x_norm2[s0:s1, None] + ref_n2[None, :] - 2.0 * (X_w[s0:s1] @ X_ref.T), 0.0)
        r_mass[s0:s1] = np.sum(np.exp(-d2b * np_dtype(inv_4eps)), axis=1, dtype=np.float64) * ref_scale
    F = np.empty((n_p, n_ex + cap_add), dtype=np_dtype)
    if F_init_np is not None:
        Fi_w = F_init_np.astype(np_dtype, copy=False)
        F[:, :n_ex] = Fi_w
        diag_res = np.maximum(1.0 - np.sum(Fi_w * Fi_w, axis=1), 0.0).astype(np_dtype, copy=False)
        Fi64 = Fi_w.astype(np.float64, copy=False)
        r_mass = r_mass - Fi64 @ (np.sum(Fi64[ref_idx], axis=0, dtype=np.float64) * ref_scale)
    else:
        diag_res = np.ones(n_p, dtype=np_dtype)
    chosen = np.empty(cap_add, dtype=np.int64)
    m_add = 0
    m_col = n_ex
    next_check = 64
    prev_deff = 0.0
    prev_m = 0
    while m_add < cap_add:
        dr64 = diag_res.astype(np.float64, copy=False)
        valid = dr64 > piv_min
        if not np.any(valid):
            break
        gain = np.where(valid, np.maximum(r_mass, 0.0) * dr64, -1.0)
        idx_j = int(np.argmax(gain))
        if gain[idx_j] <= 1e-12:
            break
        piv_pt = X_w[idx_j]
        d2_col = np.maximum(x_norm2 + x_norm2[idx_j] - 2.0 * (X_w @ piv_pt), 0.0)
        col = np.exp(-d2_col * np_dtype(inv_4eps))
        if m_col > 0:
            col = col - F[:, :m_col] @ F[idx_j, :m_col]
        piv = float(col[idx_j])
        if piv <= piv_min:
            diag_res[idx_j] = 0.0
            continue
        f_col = col / np_dtype(np.sqrt(piv))
        F[:, m_col] = f_col
        diag_res = np.maximum(diag_res - f_col * f_col, 0.0)
        diag_res[idx_j] = 0.0
        fc64 = f_col.astype(np.float64, copy=False)
        r_mass -= (float(np.sum(fc64[ref_idx], dtype=np.float64)) * ref_scale) * fc64
        chosen[m_add] = idx_j
        m_add += 1
        m_col += 1
        if m_add >= next_check:
            mean_res = float(diag_res.mean())
            stop, prev_deff = _should_stop(m_add, mean_res, chosen[:m_add], prev_deff, prev_m)
            prev_m = m_add
            if stop:
                break
            next_check = min(cap_add, max(m_add + check_step, int(m_add * 1.25)))
    return chosen[:m_add]


def select_rpcholesky_landmarks(
    X_den: np.ndarray,
    sigma_mp2: float,
    max_landmarks_cap: int = 1200,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """
    Canonical, O(1)-RAM two-stage streaming tail-residual pivoted-Cholesky landmark covering:
      - Uses deterministic canonical cell ordering for exact row-permutation invariance.
      - Uses canonical 512-point Berry-Harlim pilot + smooth block-32 check cadence.
      - For N <= 50,000: runs deterministic float64 uncovered-mass pivoted Cholesky on canonical order.
      - For N > 50,000: uses a bounded 16,384-cell canonical pool followed by a chunked streaming
        full-N Nystrom residual enrichment pass for rare and separated lineages in O(1) memory.
    """
    N = X_den.shape[0]

    if N <= 256:
        eps_pilot, d_pil = _berry_harlim_pilot(X_den.astype(np.float64))
        eps_pilot = max(eps_pilot, 0.5 * sigma_mp2 * max(1.0, d_pil), 1e-8)
        return _canonical_cell_order(X_den).astype(int), eps_pilot

    order_c = _canonical_cell_order(X_den)
    n_pil = min(N, 4096)
    pil_idx = order_c[np.linspace(0, N - 1, num=n_pil, dtype=np.int64)]
    eps_pilot, d_pil = _berry_harlim_pilot(X_den[pil_idx].astype(np.float64))
    eps_pilot = max(eps_pilot, 0.5 * sigma_mp2 * max(1.0, d_pil), 1e-8)

    cap = min(N, max_landmarks_cap)
    inv_4eps = 1.0 / (4.0 * eps_pilot)
    noise_k_floor = float(1.0 - np.exp(-sigma_mp2 / (4.0 * eps_pilot)))

    if N <= 50000:
        # Run on canonically ordered X_den for row-permutation invariance and float64 CPU/CUDA parity.
        X_ord = X_den[order_c]
        loc_chosen = _rpcholesky_on_pool(
            X_ord, inv_4eps, noise_k_floor, max_add=cap,
            existing_Z=None, device=device, use_float32=False, check_step=32,
        )
        lm_sel = order_c[loc_chosen].astype(int)
        return lm_sel[_canonical_cell_order(X_den[lm_sel])], eps_pilot

    # Large-N path (N > 50,000): bounded canonical pool + streaming full-N residual enrichment.
    pool_size = min(N, 16384)
    pool_idx = order_c[np.linspace(0, N - 1, num=pool_size, dtype=np.int64)]
    loc1 = _rpcholesky_on_pool(
        X_den[pool_idx], inv_4eps, noise_k_floor, max_add=min(cap, 768),
        existing_Z=None, device=device, use_float32=True, check_step=32,
    )
    chosen_all = list(pool_idx[loc1].astype(int))

    # Streaming full-N Nystrom residual enrichment pass for uncovered/rare lineages
    rem_budget = max(cap, 2048) - len(chosen_all)
    if rem_budget > 16 and len(chosen_all) > 0:
        Z_cur = X_den[chosen_all].astype(np.float64)
        D2_zz = cdist(Z_cur, Z_cur, metric="sqeuclidean")
        L_zz = np.linalg.cholesky(np.exp(-D2_zz * inv_4eps) + 1e-6 * np.eye(len(Z_cur))).astype(np.float32)
        Z32 = Z_cur.astype(np.float32)
        zn2 = np.sum(Z32 * Z32, axis=1)
        uncov_chunks = []
        chunk_s = 65536
        if device == "cuda" and _HAS_TORCH:
            with torch.no_grad():
                Z_t = torch.as_tensor(Z32, dtype=torch.float32, device="cuda")
                zn2_t = (Z_t * Z_t).sum(dim=1)
                L_t = torch.as_tensor(L_zz, dtype=torch.float32, device="cuda")
                for s0 in range(0, N, chunk_s):
                    s1 = min(N, s0 + chunk_s)
                    Xb = torch.as_tensor(X_den[s0:s1], dtype=torch.float32, device="cuda")
                    xn2_b = (Xb * Xb).sum(dim=1)
                    D2_b = torch.clamp(xn2_b[:, None] + zn2_t[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                    K_b = torch.exp(-D2_b * float(inv_4eps))
                    F_b = torch.linalg.solve_triangular(L_t, K_b.T, upper=False).T
                    res_b = torch.clamp(1.0 - (F_b * F_b).sum(dim=1), min=0.0)
                    hi = torch.where(res_b > float(1.0 - np.exp(-4.0)))[0]
                    if hi.numel() > 0:
                        uncov_chunks.append(hi.cpu().numpy().astype(np.int64) + s0)
                del Z_t, zn2_t, L_t
                torch.cuda.empty_cache()
        else:
            for s0 in range(0, N, chunk_s):
                s1 = min(N, s0 + chunk_s)
                Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float32)
                xn2_b = np.sum(Xb * Xb, axis=1)
                D2_b = np.maximum(xn2_b[:, None] + zn2[None, :] - 2.0 * (Xb @ Z32.T), 0.0)
                K_b = np.exp(-D2_b * inv_4eps).astype(np.float32)
                F_b = np.linalg.solve(L_zz, K_b.T).T
                res_b = np.maximum(1.0 - np.sum(F_b * F_b, axis=1), 0.0)
                hi = np.where(res_b > float(1.0 - np.exp(-4.0)))[0]
                if len(hi) > 0:
                    uncov_chunks.append(hi.astype(np.int64) + s0)
        if uncov_chunks:
            uncov_all = np.concatenate(uncov_chunks)
            if len(uncov_all) >= max(32, int(0.0005 * N)):
                u_ord = _canonical_cell_order(X_den[uncov_all])
                if len(uncov_all) > 16384:
                    pool2_idx = uncov_all[u_ord[np.linspace(0, len(uncov_all) - 1, num=16384, dtype=np.int64)]]
                else:
                    pool2_idx = uncov_all[u_ord]
                loc2 = _rpcholesky_on_pool(
                    X_den[pool2_idx], inv_4eps, noise_k_floor, max_add=min(rem_budget, 512),
                    existing_Z=Z_cur, device=device, use_float32=True, check_step=32,
                )
                if len(loc2) > 0:
                    chosen_all = sorted(set(chosen_all).union(pool2_idx[loc2].astype(int).tolist()))

    lm_sel = np.unique(np.asarray(chosen_all, dtype=int))
    return lm_sel[_canonical_cell_order(X_den[lm_sel])], eps_pilot


def _plateau_window_1d(
    d_arr: np.ndarray,
    pk: int,
    rel_prom_min: float = 0.25,
) -> tuple[int, int, float]:
    """Return Elder-Rule superlevel plateau bounds (lo, hi) and median dimension d_hat containing pk."""
    n = len(d_arr)
    thr = (1.0 - rel_prom_min) * float(d_arr[pk])
    lo = pk
    while lo > 0 and float(d_arr[lo - 1]) >= thr:
        lo -= 1
    hi = pk
    while hi < n - 1 and float(d_arr[hi + 1]) >= thr:
        hi += 1
    d_hat = max(float(np.median(d_arr[lo : hi + 1])), 0.5)
    return lo, hi, d_hat


def _plateau_bandwidth_1d(
    d_arr: np.ndarray,
    log_e: np.ndarray,
    pk: int,
    rel_prom_min: float = 0.25,
) -> tuple[float, float]:
    """
    Berry-Harlim (2016) minimax log-scale interpolation across the Elder-Rule persistent
    superlevel plateau {i : d_arr[i] >= (1 - rel_prom_min) * d_arr[pk]} containing pk.

    Since the lower discrete-sampling edge scales as eps_lo ~ n_c^{-2/d} and the upper
    curvature/extent edge scales as eps_hi ~ R_c^2, the convex log-scale combination
    alpha * log(eps_lo) + (1 - alpha) * log(eps_hi) with alpha = d / (d + 2) attains the
    exact scale-invariant asymptotic rate eps ~ R_c^{4/(d+2)} * n_c^{-2/(d+2)} without latching
    onto microscopic jitter along a flat scaling plateau.
    """
    lo, hi, d_hat = _plateau_window_1d(d_arr, pk, rel_prom_min=rel_prom_min)
    alpha = d_hat / (d_hat + 2.0)
    u = alpha * float(log_e[lo]) + (1.0 - alpha) * float(log_e[hi])
    im = int(np.argmin(np.abs(log_e - u)))
    return float(np.exp(u)), max(float(d_arr[im]), 0.5)


def local_berry_harlim_bandwidths(
    Z: np.ndarray,
    mass: np.ndarray,
    eps_fallback: float,
    sigma_mp2: float = 0.0,
    eps_hi_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-landmark Berry-Harlim (2016) local tangent bandwidths via Elder-Rule superlevel
    plateau interpolation of 2 * d(log S_a)/d(log eps) inside the local mesoscopic window
    [lo_global, 16 * eps_pilot], followed by 1-hop log-harmonic smoothing.
    """
    M = Z.shape[0]
    D2 = cdist(Z, Z, metric="sqeuclidean")
    if M <= 2:
        return np.full(M, max(eps_fallback, 1e-6)), np.ones(M), D2

    D2_pos = np.where(D2 > 1e-12, D2, np.inf)
    min_d2 = np.min(D2_pos, axis=1)
    min_d2_fin = min_d2[np.isfinite(min_d2)]
    nn1_lo = (
        float(np.percentile(min_d2_fin, 1.0)) / (8.0 * np.log(max(M, 2)))
        if len(min_d2_fin) > 0
        else 1e-10
    )
    lo_global = max(1e-10, 0.5 * float(sigma_mp2), nn1_lo)
    hi_global = max(lo_global * 10.0, float(eps_fallback) * 16.0, float(eps_hi_floor) * 16.0)
    eps_grid = np.geomspace(lo_global, hi_global, 48)
    log_e = np.log(eps_grid)
    n_g = len(eps_grid)

    w = mass / (mass.sum() + 1e-30)
    d_mat = np.empty((M, n_g), dtype=np.float64)
    dp_mat = np.empty((M, n_g), dtype=np.float64)
    neff_mat = np.empty((M, n_g), dtype=np.float64)
    for gi, eps in enumerate(eps_grid):
        K = np.exp(-D2 / (4.0 * eps))
        Kw = K * w[None, :]
        S = np.maximum(Kw.sum(axis=1), 1e-300)
        P = Kw / S[:, None]
        U = D2 / (2.0 * eps)
        mU = np.sum(np.where(P > 0.0, P * U, 0.0), axis=1)
        vU = np.sum(np.where(P > 0.0, P * (U - mU[:, None]) ** 2, 0.0), axis=1)
        d_mat[:, gi] = mU
        dp_mat[:, gi] = 0.5 * vU - mU
        neff_mat[:, gi] = 1.0 / np.maximum(np.sum(P * P, axis=1), 1e-30)

    # Exact analytic local Berry-Harlim peak selection:
    # d_a(eps) = E_p[U] and d_a'(log eps) = 0.5 * Var_p(U) - d_a(eps), where U = D^2 / (2 * eps).
    # Select the smallest-scale continuous local maximum (sign change of d_a' from >= 0 to < 0,
    # d_a >= 0.5) whose Elder-Rule superlevel plateau satisfies Wishart inverse-precision
    # nonsingularity (centered DOF nu = n_eff - 1 > d_hat + 1, i.e., median n_eff >= d_hat + 2),
    # eliminating microscopic 1-NN/2-NN bumps without any global half-maximum cutoff.
    best_eps = np.empty(M, dtype=np.float64)
    best_d = np.empty(M, dtype=np.float64)
    for a in range(M):
        da = d_mat[a]
        dp = dp_mat[a]
        ne = neff_mat[a]
        pk = int(np.argmax(da))
        for gi in range(pk):
            if dp[gi] >= 0.0 and dp[gi + 1] < 0.0:
                cand = gi if da[gi] >= da[gi + 1] else gi + 1
                if da[cand] >= 0.5:
                    lo, hi, d_hat = _plateau_window_1d(da, cand)
                    if float(np.median(ne[lo : hi + 1])) >= d_hat + 2.0:
                        pk = cand
                        break
        if da[pk] >= 0.5:
            best_eps[a], best_d[a] = _plateau_bandwidth_1d(da, log_e, pk)
        else:
            best_eps[a] = eps_grid[pk]
            best_d[a] = da[pk]

    still_bad = best_d <= 0.1
    if np.any(still_bad):
        D2_s = np.sort(D2, axis=1)
        k_fb = min(4, M - 1)
        best_eps[still_bad] = np.clip(D2_s[still_bad, k_fb] / 4.0, 1e-8, float(hi_global))
        best_d[still_bad] = 1.0

    K_sm = np.exp(-D2 / (4.0 * np.sqrt(np.outer(best_eps, best_eps))))
    P_sm = K_sm * w[None, :]
    P_sm /= np.maximum(P_sm.sum(axis=1, keepdims=True), 1e-30)
    eps_smooth = np.exp(P_sm @ np.log(np.maximum(best_eps, 1e-10)))
    return eps_smooth, np.clip(best_d, 0.5, float(Z.shape[1])), D2


def nystrom_stream_stats(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    time_labels: np.ndarray | None = None,
    potency: np.ndarray | None = None,
    velocity_den: np.ndarray | None = None,
    device: str = "cpu",
    batch_size: int = 16384,
) -> dict:
    """
    Single-pass streaming O(N * M) Nystrom statistics on CPU or CUDA.
    Also streams exact per-landmark hard-assigned cell potency counts, sums, and squared sums
    (zero extra passes, O(M) memory) for calibrated FWER orientation-identifiability testing.
    """
    N = X_den.shape[0]
    M = Z.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)

    mass = np.zeros(M, dtype=np.float64)
    z_cell = np.empty(N, dtype=np.float64)
    argmax_lm = np.empty(N, dtype=np.int32)

    uniq_t = None
    t_mass = None
    tl_binned = None
    time_cell_cnt = None
    time_cell_sum = None
    time_cell_sq = None
    if time_labels is not None:
        tl_raw = np.asarray(time_labels, dtype=np.float64)
        fin_tl = tl_raw[np.isfinite(tl_raw)]
        uniq_raw = np.sort(np.unique(fin_tl))
        # Automatic quantile slicing for continuous float timestamps: avoids O(N) empty Sinkhorn slices
        max_slices = max(20, min(64, max(2, M // 6)))
        if len(uniq_raw) > max_slices:
            edges = np.quantile(fin_tl, np.linspace(0.0, 1.0, max_slices + 1))
            edges = np.unique(edges)
            if len(edges) >= 3:
                bin_ids = np.clip(np.searchsorted(edges[1:-1], tl_raw, side="right"), 0, len(edges) - 2)
                bin_centers = np.array([
                    float(np.mean(fin_tl[(fin_tl >= edges[b]) & (fin_tl <= edges[b + 1])]))
                    for b in range(len(edges) - 1)
                ], dtype=np.float64)
                tl_binned = np.where(np.isfinite(tl_raw), bin_centers[bin_ids], np.nan)
                uniq_t = np.sort(np.unique(tl_binned[np.isfinite(tl_binned)]))
            else:
                tl_binned = tl_raw
                uniq_t = uniq_raw
        else:
            tl_binned = tl_raw
            uniq_t = uniq_raw
        t_mass = np.zeros((len(uniq_t), M), dtype=np.float64)
        time_cell_cnt = np.zeros(M, dtype=np.float64)
        time_cell_sum = np.zeros(M, dtype=np.float64)
        time_cell_sq = np.zeros(M, dtype=np.float64)

    pot_num = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_cnt = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_sum = np.zeros(M, dtype=np.float64) if potency is not None else None
    pot_cell_sq = np.zeros(M, dtype=np.float64) if potency is not None else None
    vel_num = np.zeros((M, X_den.shape[1]), dtype=np.float64) if velocity_den is not None else None

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if N > 50000 else torch.float64
            Z_t = torch.as_tensor(Z, dtype=t_dtype, device="cuda")
            z_norm2 = (Z_t * Z_t).sum(dim=1)
            inv_t = torch.as_tensor(inv_4eps, dtype=t_dtype, device="cuda")
            mass_t = torch.zeros(M, dtype=torch.float64, device="cuda")
            pot_t_all = torch.as_tensor(potency, dtype=t_dtype, device="cuda") if potency is not None else None
            pot_num_t = torch.zeros(M, dtype=torch.float64, device="cuda") if potency is not None else None
            vel_num_t = torch.zeros((M, X_den.shape[1]), dtype=torch.float64, device="cuda") if velocity_den is not None else None
            t_mass_t = torch.zeros((len(uniq_t), M), dtype=torch.float64, device="cuda") if uniq_t is not None else None

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                amax = torch.argmax(A, dim=1)
                am_np = amax.cpu().numpy().astype(np.int32)
                argmax_lm[s0:s1] = am_np
                K = torch.exp(A)
                zs = K.sum(dim=1)
                z_cell[s0:s1] = zs.cpu().numpy().astype(np.float64)
                A_shift = A - A.max(dim=1, keepdim=True).values
                W = torch.exp(A_shift)
                W = W / (W.sum(dim=1, keepdim=True) + 1e-30)
                mass_t += W.sum(dim=0, dtype=torch.float64)
                if pot_num_t is not None and pot_t_all is not None:
                    pot_num_t += (W.T @ pot_t_all[s0:s1]).to(torch.float64)
                    pb = np.asarray(potency[s0:s1], dtype=np.float64)
                    fin_p = np.isfinite(pb)
                    if np.any(fin_p):
                        am_f = am_np[fin_p]
                        pb_f = pb[fin_p]
                        pot_cell_cnt += np.bincount(am_f, minlength=M)
                        pot_cell_sum += np.bincount(am_f, weights=pb_f, minlength=M)
                        pot_cell_sq += np.bincount(am_f, weights=pb_f * pb_f, minlength=M)
                if vel_num_t is not None and velocity_den is not None:
                    Vb = torch.as_tensor(velocity_den[s0:s1], dtype=t_dtype, device="cuda")
                    vel_num_t += (W.T @ Vb).to(torch.float64)
                if t_mass_t is not None and tl_binned is not None:
                    tb = tl_binned[s0:s1]
                    fin_t = np.isfinite(tb)
                    if np.any(fin_t):
                        am_t = am_np[fin_t]
                        tb_f = tb[fin_t]
                        time_cell_cnt += np.bincount(am_t, minlength=M)
                        time_cell_sum += np.bincount(am_t, weights=tb_f, minlength=M)
                        time_cell_sq += np.bincount(am_t, weights=tb_f * tb_f, minlength=M)
                    for ti, tv in enumerate(uniq_t):
                        m_ti = (tb == tv)
                        if np.any(m_ti):
                            idx_ti = torch.as_tensor(np.where(m_ti)[0], dtype=torch.long, device="cuda")
                            t_mass_t[ti] += W[idx_ti].sum(dim=0, dtype=torch.float64)

            mass = mass_t.cpu().numpy()
            if pot_num_t is not None:
                pot_num = pot_num_t.cpu().numpy()
            if vel_num_t is not None:
                vel_num = vel_num_t.cpu().numpy()
            if t_mass_t is not None:
                t_mass = t_mass_t.cpu().numpy()
            del Z_t, z_norm2, inv_t, mass_t
            torch.cuda.empty_cache()
    else:
        Z_w = np.ascontiguousarray(Z, dtype=np.float64)
        z_norm2 = np.sum(Z_w * Z_w, axis=1)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
            xb_n2 = np.sum(Xb * Xb, axis=1)
            D2 = np.maximum(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_w.T), 0.0)
            A = -D2 * inv_4eps[None, :]
            am_np = np.argmax(A, axis=1).astype(np.int32)
            argmax_lm[s0:s1] = am_np
            K = np.exp(A)
            z_cell[s0:s1] = K.sum(axis=1)
            A_shift = A - np.max(A, axis=1, keepdims=True)
            W = np.exp(A_shift)
            W /= (W.sum(axis=1, keepdims=True) + 1e-30)
            mass += W.sum(axis=0)
            if pot_num is not None and potency is not None:
                pb = np.asarray(potency[s0:s1], dtype=np.float64)
                pot_num += W.T @ pb
                fin_p = np.isfinite(pb)
                if np.any(fin_p):
                    am_f = am_np[fin_p]
                    pb_f = pb[fin_p]
                    pot_cell_cnt += np.bincount(am_f, minlength=M)
                    pot_cell_sum += np.bincount(am_f, weights=pb_f, minlength=M)
                    pot_cell_sq += np.bincount(am_f, weights=pb_f * pb_f, minlength=M)
            if vel_num is not None and velocity_den is not None:
                vel_num += W.T @ np.asarray(velocity_den[s0:s1], dtype=np.float64)
            if t_mass is not None and tl_binned is not None:
                tb = tl_binned[s0:s1]
                fin_t = np.isfinite(tb)
                if np.any(fin_t):
                    am_t = am_np[fin_t]
                    tb_f = tb[fin_t]
                    time_cell_cnt += np.bincount(am_t, minlength=M)
                    time_cell_sum += np.bincount(am_t, weights=tb_f, minlength=M)
                    time_cell_sq += np.bincount(am_t, weights=tb_f * tb_f, minlength=M)
                for ti, tv in enumerate(uniq_t):
                    m_ti = (tb == tv)
                    if np.any(m_ti):
                        t_mass[ti] += W[m_ti].sum(axis=0)

    mass_safe = np.maximum(mass, 1e-12)
    out = {
        "mass": mass / (mass.sum() + 1e-30),
        "raw_mass": mass,
        "z_cell": z_cell,
        "z_sorted": np.sort(z_cell),
        "argmax_lm": argmax_lm,
    }
    if pot_num is not None:
        out["potency_lm"] = pot_num / mass_safe
        out["pot_cell_cnt"] = pot_cell_cnt
        out["pot_cell_sum"] = pot_cell_sum
        out["pot_cell_sq"] = pot_cell_sq
    if vel_num is not None:
        out["velocity_lm"] = vel_num / mass_safe[:, None]
    if t_mass is not None and uniq_t is not None:
        t_slice_mass = t_mass.sum(axis=1)
        rhos = t_mass / np.maximum(t_slice_mass[:, None], 1e-12)
        out["rhos"] = rhos
        out["t_slice_mass"] = t_slice_mass
        out["uniq_t"] = uniq_t
        out["tl_binned"] = tl_binned
        out["time_cell_cnt"] = time_cell_cnt
        out["time_cell_sum"] = time_cell_sum
        out["time_cell_sq"] = time_cell_sq
    return out


def nystrom_lift_streaming(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    fields_1d: dict[str, np.ndarray],
    fields_2d: dict[str, np.ndarray],
    theta_lm: np.ndarray | None = None,
    device: str = "cpu",
    batch_size: int = 16384,
    out2_dtype=None,
    lm_comp: np.ndarray | None = None,
    owner_lm: np.ndarray | None = None,
) -> dict:
    """Streaming O(N * M) Nystrom partition-of-unity lifting (CPU or CUDA); uses float32 for 2D outputs at N > 50k."""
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

    use_comp_mask = False
    lm_comp_arr: np.ndarray | None = None
    owner_arr: np.ndarray | None = None
    if lm_comp is not None:
        lm_comp_arr = np.asarray(lm_comp, dtype=np.int64)
        if lm_comp_arr.ndim != 1 or lm_comp_arr.shape[0] != Z.shape[0]:
            raise ValueError(
                f"lm_comp must be 1D of length M={Z.shape[0]}, got shape {lm_comp_arr.shape}."
            )
        if lm_comp_arr.size > 0 and int(lm_comp_arr.min()) != int(lm_comp_arr.max()):
            use_comp_mask = True
            if owner_lm is not None:
                owner_arr = np.asarray(owner_lm, dtype=np.int64)
                if owner_arr.ndim != 1 or owner_arr.shape[0] != N:
                    raise ValueError(
                        f"owner_lm must be 1D of length N={N}, got shape {owner_arr.shape}."
                    )

    fin_1d = {k: np.isfinite(v) for k, v in fields_1d.items()}
    val_1d = {k: np.where(fin_1d[k], v, 0.0) for k, v in fields_1d.items()}
    if theta_lm is not None:
        fin_th = np.isfinite(theta_lm)
        sin_th = np.where(fin_th, np.sin(theta_lm), 0.0)
        cos_th = np.where(fin_th, np.cos(theta_lm), 0.0)

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if out2_dtype == np.float32 else torch.float64
            Z_t = torch.as_tensor(Z, dtype=t_dtype, device="cuda")
            z_norm2 = (Z_t * Z_t).sum(dim=1)
            inv_t = torch.as_tensor(inv_4eps, dtype=t_dtype, device="cuda")
            f1_val_t = {k: torch.as_tensor(v, dtype=t_dtype, device="cuda") for k, v in val_1d.items()}
            f1_fin_t = {k: torch.as_tensor(fin_1d[k], dtype=t_dtype, device="cuda") for k in fields_1d}
            f2_t = {k: torch.as_tensor(v, dtype=t_dtype, device="cuda") for k, v in fields_2d.items()}
            if theta_lm is not None:
                sth_t = torch.as_tensor(sin_th, dtype=t_dtype, device="cuda")
                cth_t = torch.as_tensor(cos_th, dtype=t_dtype, device="cuda")
                fth_t = torch.as_tensor(fin_th, dtype=t_dtype, device="cuda")
            lm_comp_t = (
                torch.as_tensor(lm_comp_arr, dtype=torch.int64, device="cuda")
                if use_comp_mask
                else None
            )
            zero_t = torch.zeros((), dtype=t_dtype, device="cuda") if use_comp_mask else None
            neg_inf_t = torch.tensor(float("-inf"), dtype=t_dtype, device="cuda") if use_comp_mask else None

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                am_t = torch.argmax(A, dim=1)
                am_np = am_t.cpu().numpy().astype(np.int32)
                argmax_lm[s0:s1] = am_np
                K = torch.exp(A)
                z_cell[s0:s1] = K.sum(dim=1).cpu().numpy().astype(np.float64)
                if use_comp_mask:
                    if owner_arr is not None:
                        own_comp_np = lm_comp_arr[owner_arr[s0:s1]]
                        own_comp_t = torch.as_tensor(own_comp_np, dtype=torch.int64, device="cuda")
                        same_c = lm_comp_t[None, :] == own_comp_t[:, None]
                        if np.array_equal(own_comp_np, lm_comp_arr[am_np]):
                            A_shift = A - A.max(dim=1, keepdim=True).values
                            W = torch.where(same_c, torch.exp(A_shift), zero_t)
                        else:
                            A_m = torch.where(same_c, A, neg_inf_t)
                            A_shift = A_m - A_m.max(dim=1, keepdim=True).values
                            W = torch.where(same_c, torch.exp(A_shift), zero_t)
                    else:
                        same_c = lm_comp_t[None, :] == lm_comp_t[am_t][:, None]
                        A_shift = A - A.max(dim=1, keepdim=True).values
                        W = torch.where(same_c, torch.exp(A_shift), zero_t)
                else:
                    A_shift = A - A.max(dim=1, keepdim=True).values
                    W = torch.exp(A_shift)
                W = W / (W.sum(dim=1, keepdim=True) + 1e-30)
                for k in fields_1d:
                    wf_t = W @ f1_fin_t[k]
                    val_t = (W @ f1_val_t[k]) / torch.clamp(wf_t, min=1e-30)
                    val_np = val_t.cpu().numpy().astype(np.float64)
                    val_np[wf_t.cpu().numpy() < 0.5] = np.nan
                    out[k][s0:s1] = val_np
                for k in fields_2d:
                    out[k][s0:s1] = (W @ f2_t[k]).cpu().numpy().astype(out2_dtype, copy=False)
                if theta_lm is not None:
                    wft = (W @ fth_t).cpu().numpy()
                    s_v = (W @ sth_t).cpu().numpy()
                    c_v = (W @ cth_t).cpu().numpy()
                    ang = np.arctan2(s_v, c_v) % (2.0 * np.pi)
                    ang[wft < 0.5] = np.nan
                    out["cyclic_phase"][s0:s1] = ang
            del Z_t, z_norm2, inv_t, lm_comp_t, zero_t, neg_inf_t
            torch.cuda.empty_cache()
    else:
        Z_w = np.ascontiguousarray(Z, dtype=np.float64)
        z_norm2 = np.sum(Z_w * Z_w, axis=1)
        M_z = Z_w.shape[0]
        bs = min(batch_size, N)
        W_buf = np.empty((bs, M_z), dtype=np.float64)
        G_buf = np.empty((bs, M_z), dtype=np.float64)
        same_buf = np.empty((bs, M_z), dtype=bool) if use_comp_mask else None
        fin_f = {k: fin_1d[k].astype(np.float64) for k in fields_1d}
        fin_groups: dict[bytes, list[str]] = {}
        for k in fields_1d:
            fin_groups.setdefault(fin_1d[k].tobytes(), []).append(k)
        fin_th_f = fin_th.astype(np.float64) if theta_lm is not None else None
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            b = s1 - s0
            Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
            xb_n2 = np.sum(Xb * Xb, axis=1)
            W = W_buf[:b]
            G = G_buf[:b]
            np.matmul(Xb, Z_w.T, out=G)
            G *= 2.0
            np.add(xb_n2[:, None], z_norm2[None, :], out=W)
            W -= G
            np.maximum(W, 0.0, out=W)
            np.negative(W, out=W)
            W *= inv_4eps[None, :]
            am_b = np.argmax(W, axis=1).astype(np.int32)
            argmax_lm[s0:s1] = am_b
            np.exp(W, out=G)
            z_cell[s0:s1] = G.sum(axis=1)
            if use_comp_mask:
                same_c = same_buf[:b]
                if owner_arr is not None:
                    own_comp = lm_comp_arr[owner_arr[s0:s1]]
                    np.equal(lm_comp_arr[None, :], own_comp[:, None], out=same_c)
                    if np.array_equal(own_comp, lm_comp_arr[am_b]):
                        W -= np.max(W, axis=1, keepdims=True)
                        np.exp(W, out=W)
                        W *= same_c
                    else:
                        W[~same_c] = -np.inf
                        W -= np.max(W, axis=1, keepdims=True)
                        np.exp(W, out=W)
                else:
                    own_comp = lm_comp_arr[am_b]
                    np.equal(lm_comp_arr[None, :], own_comp[:, None], out=same_c)
                    W -= np.max(W, axis=1, keepdims=True)
                    np.exp(W, out=W)
                    W *= same_c
            else:
                W -= np.max(W, axis=1, keepdims=True)
                np.exp(W, out=W)
            W /= (W.sum(axis=1, keepdims=True) + 1e-30)
            for ks in fin_groups.values():
                wf = W @ fin_f[ks[0]]
                den = np.maximum(wf, 1e-30)
                bad = wf < 0.5
                for k in ks:
                    v = (W @ val_1d[k]) / den
                    v[bad] = np.nan
                    out[k][s0:s1] = v
            for k, arr in fields_2d.items():
                out[k][s0:s1] = (W @ arr).astype(out2_dtype, copy=False)
            if theta_lm is not None:
                wf = W @ fin_th_f
                ang = np.arctan2(W @ sin_th, W @ cos_th) % (2.0 * np.pi)
                ang[wf < 0.5] = np.nan
                out["cyclic_phase"][s0:s1] = ang

    out["z_cell"] = z_cell
    out["argmax_lm"] = argmax_lm
    return out


def _witness_merge_components(
    r2_a: np.ndarray,
    D2: np.ndarray,
    comp_lm: np.ndarray,
    adj_local: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Merge local-tangent-ball connected components linked by the exact Cech 1-simplex
    nerve of the cover {B(z_a, r_a)}: components c1 and c2 merge iff some pair of balls
    intersects (||z_a - z_b|| <= r_a + r_b), linking each merged pair by its single
    closest landmark edge in adj_local without adding dense cross-branch edges.
    """
    n_comp = int(comp_lm.max()) + 1 if len(comp_lm) > 0 else 0
    if n_comp <= 1:
        return comp_lm, n_comp

    r_a = np.sqrt(np.maximum(r2_a, 0.0))
    members = [np.flatnonzero(comp_lm == c) for c in range(n_comp)]
    bridge = np.zeros((n_comp, n_comp), dtype=bool)
    for c1_i in range(n_comp):
        la = members[c1_i]
        if len(la) < 3:
            continue
        for c2_i in range(c1_i + 1, n_comp):
            lb = members[c2_i]
            if len(lb) < 3:
                continue
            sub_d2 = D2[np.ix_(la, lb)]
            if np.any(sub_d2 <= (r_a[la, None] + r_a[None, lb]) ** 2):
                bridge[c1_i, c2_i] = bridge[c2_i, c1_i] = True
                flat_k = int(np.argmin(sub_d2))
                a_star = int(la[flat_k // len(lb)])
                b_star = int(lb[flat_k % len(lb)])
                adj_local[a_star, b_star] = adj_local[b_star, a_star] = True

    if not np.any(bridge):
        return comp_lm, n_comp

    _, new_lbl = connected_components(sp.csr_matrix(bridge.astype(int)), directed=False)
    merged = new_lbl[comp_lm]
    _, merged = np.unique(merged, return_inverse=True)
    return merged, int(merged.max()) + 1


def _canonical_component_order(
    comp_lm: np.ndarray,
    argmax_lm: np.ndarray,
    n_comp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Canonicalize component IDs into a row-permutation- and orthogonal-rotation-invariant
    order: largest cell count first, then largest landmark count, then smallest canonical
    landmark index (assuming canonically ordered landmarks).
    """
    if n_comp <= 1:
        return comp_lm, comp_lm[argmax_lm]
    M = len(comp_lm)
    n_cells = np.bincount(comp_lm[argmax_lm], minlength=n_comp)
    n_lms = np.bincount(comp_lm, minlength=n_comp)
    min_lm = np.full(n_comp, M, dtype=np.int64)
    for c in range(n_comp):
        idx_c = np.flatnonzero(comp_lm == c)
        if len(idx_c) > 0:
            min_lm[c] = int(idx_c[0])
    order = sorted(range(n_comp), key=lambda c: (-int(n_cells[c]), -int(n_lms[c]), int(min_lm[c])))
    remap = np.empty(n_comp, dtype=comp_lm.dtype)
    for new_c, old_c in enumerate(order):
        remap[old_c] = new_c
    comp_lm_new = remap[comp_lm]
    return comp_lm_new, comp_lm_new[argmax_lm]


def _build_tangent_graph_components(
    D2: np.ndarray,
    eps_a: np.ndarray,
    d_loc_a: np.ndarray,
    argmax_lm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Build local chi^2_d tangent-ball kernel, adjacency graph, and Cech-merged components."""
    M = len(eps_a)
    r2_a = 2.0 * (d_loc_a + np.sqrt(2.0 * d_loc_a)) * eps_a
    r2_mat = np.sqrt(np.outer(r2_a, r2_a))
    eps_geom = np.sqrt(np.outer(eps_a, eps_a))
    K_sym = np.exp(-D2 / (4.0 * eps_geom))
    adj_local = (D2 <= r2_mat) & (~np.eye(M, dtype=bool))
    if M > 1:
        for a_iso in np.where(adj_local.sum(axis=1) == 0)[0]:
            nb = int(np.argmin(np.where(np.arange(M) == a_iso, np.inf, D2[a_iso])))
            if D2[a_iso, nb] <= 2.0 * r2_mat[a_iso, nb]:
                adj_local[a_iso, nb] = adj_local[nb, a_iso] = True
    _, comp_lm = connected_components(sp.csr_matrix(adj_local.astype(int)), directed=False)
    _, comp_lm = np.unique(comp_lm, return_inverse=True)
    comp_lm, n_comp = _witness_merge_components(r2_a, D2, comp_lm, adj_local)
    comp_lm, comp_cell = _canonical_component_order(comp_lm, argmax_lm, n_comp)
    return r2_a, r2_mat, K_sym, adj_local, comp_lm, n_comp, comp_cell


def _compute_laplace_beltrami_op(
    Mc: int,
    D2c: np.ndarray,
    Kc: np.ndarray,
    r2_c: np.ndarray,
    mc: np.ndarray,
    eps_bar_c: float,
    adj_c: np.ndarray | None = None,
) -> dict:
    """Lazy Coifman-Lafon alpha=1 Laplace-Beltrami operator with enforced exp(-mu_k/mu_2) < 1e-4 tail bound."""
    support = (D2c <= 2.0 * r2_c) if adj_c is None else ((D2c <= 2.0 * r2_c) | adj_c)
    K_use = np.where(support, Kc, 0.0)
    np.fill_diagonal(K_use, 0.0)
    if Mc > 1:
        row_max = K_use.max(axis=1)
        for zr in np.where(row_max <= 1e-30)[0]:
            nb = int(np.argmin(np.where(np.arange(Mc) == zr, np.inf, D2c[zr])))
            K_use[zr, nb] = 1.0
            K_use[nb, zr] = 1.0
    q_c = np.maximum(K_use @ mc + mc, 1e-30)
    K_a = K_use / np.outer(q_c, q_c)
    W_raw = K_a * mc[None, :]
    deg = np.maximum(W_raw.sum(axis=1), 1e-30)
    P = 0.5 * (np.eye(Mc) + W_raw / deg[:, None])
    pi = mc * deg
    pi = pi / (pi.sum() + 1e-30)
    if Mc <= 2:
        return {"P": P, "pi": pi, "evals": np.ones(Mc), "psi": np.ones((Mc, Mc)), "mu": np.zeros(Mc)}

    sp_i = np.sqrt(pi)
    S = (sp_i[:, None] * P) / (sp_i[None, :] + 1e-30)
    S = 0.5 * (S + S.T)
    k_spec = min(Mc - 2, max(32, int(np.ceil(2.5 * np.sqrt(Mc)))))
    if Mc > _DENSE_EIGH_MAX and k_spec < Mc // 2:
        S_sp = sp.csr_matrix(S)
        v0_geo = np.ones(Mc, dtype=np.float64) / np.sqrt(float(Mc))
        evals, evecs = None, None
        try:
            ev_try, evec_try = eigsh(S_sp, k=k_spec, which="LA", v0=v0_geo, maxiter=2000)
            ord_t = np.argsort(ev_try)[::-1]
            ev_t = np.clip(ev_try[ord_t], -1.0, 1.0)
            mu_t = np.maximum(1.0 - ev_t, 0.0) / max(eps_bar_c, 1e-12)
            mu2_t = max(float(mu_t[2]) if len(mu_t) > 2 else float(mu_t[1]), 1e-12)
            # Enforce exact exp(-mu_k / mu_2) < 1e-4 tail bound; if unmet, fall back to exact dense eigh!
            if float(np.exp(-mu_t[-1] / mu2_t)) < 1e-4:
                evals, evecs = ev_try, evec_try
        except Exception:
            evals, evecs = None, None
        if evals is None:
            evals, evecs = eigh(S)
    else:
        evals, evecs = eigh(S)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], -1.0, 1.0)
    evecs = evecs[:, order]
    psi = evecs / (sp_i[:, None] + 1e-30)
    mu = np.maximum(1.0 - evals, 0.0) / max(eps_bar_c, 1e-12)
    return {"P": P, "pi": pi, "evals": evals, "psi": psi, "mu": mu}



def _stream_velocity_raw_subspace(
    X_den: np.ndarray,
    Z: np.ndarray,
    eps_a: np.ndarray,
    raw_mass: np.ndarray,
    velocity_prior,
    V_r: np.ndarray,
    batch_size: int = 16384,
    col_block: int = 4096,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Overflow/underflow-safe streaming Nystrom aggregation of raw ambient velocity_prior
    for the D > r subspace isotropy F-test (handles dense, scipy.sparse, and backed h5py).
    Returns (vel_raw_lm, None, None) when D <= col_block so each component rescales before
    squaring, or (None, vel_par_lm, vel_raw_gram) with O(M * col_block + M^2) peak memory
    when D > col_block.
    """
    N, D = velocity_prior.shape
    M = Z.shape[0]
    r = V_r.shape[1]
    v_max = 0.0
    for s0 in range(0, N, batch_size):
        blk = velocity_prior[s0 : min(N, s0 + batch_size)]
        if sp.issparse(blk):
            if blk.nnz > 0:
                bm = float(np.max(np.abs(blk.data)))
                if bm > v_max:
                    v_max = bm
        else:
            arr = np.asarray(blk)
            if arr.size > 0:
                bm = float(np.max(np.abs(arr)))
                if bm > v_max:
                    v_max = bm
    if v_max <= 0.0 or not np.isfinite(v_max):
        return None, None, None

    Z_w = np.ascontiguousarray(Z, dtype=np.float64)
    z_norm2 = np.sum(Z_w * Z_w, axis=1)
    inv_4eps = 1.0 / (4.0 * np.maximum(eps_a, 1e-12))
    mass_safe = np.maximum(raw_mass, 1e-12)[:, None]

    def _row_weights(s0: int, s1: int) -> np.ndarray:
        Xb = np.ascontiguousarray(X_den[s0:s1], dtype=np.float64)
        D2 = np.maximum(np.sum(Xb * Xb, axis=1)[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_w.T), 0.0)
        A = -D2 * inv_4eps[None, :]
        A -= np.max(A, axis=1, keepdims=True)
        W = np.exp(A)
        W /= (W.sum(axis=1, keepdims=True) + 1e-30)
        return W

    if D <= col_block:
        num = np.zeros((M, D), dtype=np.float64)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            W = _row_weights(s0, s1)
            vb = _read_rows_dense(velocity_prior, slice(s0, s1), dtype=np.float64) / v_max
            num += W.T @ vb
        return num / mass_safe, None, None

    vel_par_lm = np.zeros((M, r), dtype=np.float64)
    vel_raw_gram = np.zeros((M, M), dtype=np.float64)
    for c0 in range(0, D, col_block):
        c1 = min(D, c0 + col_block)
        num = np.zeros((M, c1 - c0), dtype=np.float64)
        for s0 in range(0, N, batch_size):
            s1 = min(N, s0 + batch_size)
            W = _row_weights(s0, s1)
            blk = velocity_prior[s0:s1]
            sub_c = blk.tocsr()[:, c0:c1].toarray() if sp.issparse(blk) else np.asarray(blk[:, c0:c1])
            vb = np.asarray(sub_c, dtype=np.float64) / v_max
            num += W.T @ vb
        v_blk = num / mass_safe
        vel_par_lm += v_blk @ V_r[c0:c1]
        vel_raw_gram += v_blk @ v_blk.T
    return None, vel_par_lm, vel_raw_gram


def build_mesoscopic_substrate(
    X,
    time_labels: np.ndarray | None = None,
    potency_prior: np.ndarray | None = None,
    velocity_prior: np.ndarray | None = None,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """
    Build the complete streaming mesoscopic geometric substrate on X in R^{N x D}
    (supporting dense arrays, scipy.sparse matrices, and backed h5py/AnnData datasets).
    """
    dev = resolve_device(device)
    N, D = X.shape
    gd = gavish_donoho_denoise(X, seed=seed, device=dev)
    X_den = gd["X_den"]

    vel_den = None
    rms_raw = float(gd["rms_scale"])
    if velocity_prior is not None and gd["r_gd"] > 0 and rms_raw > 0.0:
        proj = gd["V_r"] * (gd["shrink"] / rms_raw)[None, :]
        vel_den = _project_linear_streaming(velocity_prior, np.zeros((1, D), dtype=np.float64), proj, device=dev)

    if gd["r_gd"] == 0:
        M0 = min(N, 256)
        order_c = _canonical_cell_order(X_den)
        lm_idx = order_c[np.linspace(0, N - 1, num=M0, dtype=np.int64)].astype(int)
        Z = X_den[lm_idx].astype(np.float64)
        D2 = cdist(Z, Z, metric="sqeuclidean")
        off = D2[D2 > 1e-12]
        eps0 = max(float(np.median(off)) / 4.0 if len(off) > 0 else 1.0, 1e-6)
        eps_a = np.full(M0, eps0, dtype=np.float64)
        st = nystrom_stream_stats(X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev)
        z_ref = st["z_cell"].copy()
        z_ref[lm_idx] = np.maximum(z_ref[lm_idx] - 1.0, 0.0)
        z_sorted = np.sort(z_ref)
        return {
            "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M0, "device": dev,
            "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": np.full(M0, float(D)),
            "mass": st["mass"], "z_cell": st["z_cell"], "z_sorted": z_sorted, "argmax_lm": st["argmax_lm"],
            "potency_lm": st.get("potency_lm"), "pot_cell_cnt": st.get("pot_cell_cnt"),
            "pot_cell_sum": st.get("pot_cell_sum"), "pot_cell_sq": st.get("pot_cell_sq"),
            "velocity_lm": st.get("velocity_lm"),
            "rhos": st.get("rhos"), "t_slice_mass": st.get("t_slice_mass"), "uniq_t": st.get("uniq_t"), "tl_binned": st.get("tl_binned"),
            "time_cell_cnt": st.get("time_cell_cnt"), "time_cell_sum": st.get("time_cell_sum"),
            "time_cell_sq": st.get("time_cell_sq"),
            "comp_lm": np.zeros(M0, dtype=int), "comp_cell": np.zeros(N, dtype=int),
            "n_components": 1,
            "components": [{
                "cid": 0, "lm_idx": np.arange(M0), "cell_idx": np.arange(N),
                "M_c": M0, "N_c": N, "Z_c": Z, "D2_c": D2, "eps_c": eps_a, "eps_bar": eps0,
                "mass_c": st["mass"], "d_c": float(D), "K_c": np.exp(-D2 / (4.0 * eps0)),
                "op_one": None, "mu1": 1.0,
            }],
        }

    sig_geom2 = float(gd.get("sigma_entry2", gd["sigma_mp2"]))
    lm_idx, eps_pilot = select_rpcholesky_landmarks(X_den, sig_geom2, device=dev)
    Z = X_den[lm_idx].astype(np.float64)
    M = len(lm_idx)

    # First pass at pilot bandwidth for landmark masses
    st_pil = nystrom_stream_stats(X_den, Z, np.full(M, eps_pilot), device=dev)
    eps_a, d_loc_a, D2 = local_berry_harlim_bandwidths(
        Z, st_pil["mass"], eps_pilot, sigma_mp2=sig_geom2, eps_hi_floor=gd["sigma_mp2"],
    )

    # Second pass at exact local Berry-Harlim bandwidths
    st = nystrom_stream_stats(
        X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev,
    )
    mass = st["mass"]
    argmax_lm = st["argmax_lm"]

    r2_a, r2_mat, K_sym, adj_local, comp_lm, n_comp, comp_cell = _build_tangent_graph_components(
        D2, eps_a, d_loc_a, argmax_lm,
    )

    # Per-coarse-component recursive landmark refinement:
    # On heterogeneous multi-lineage atlases (e.g. 50-200 lineages), if any coarse component has
    # N_c >= 32 cells but too few landmarks (M_c < min(N_c, 10)), enrich it locally to 12 so every
    # lineage has enough resolution to recover its true topology!
    if n_comp >= 2:
        new_lm_list = []
        new_comp_lm = []
        did_refine = False
        for cid_r in range(n_comp):
            lm_r = np.where(comp_lm == cid_r)[0]
            cell_r = np.where(comp_cell == cid_r)[0]
            if len(cell_r) >= 32 and len(lm_r) < min(len(cell_r), 10):
                did_refine = True
                target_r = min(len(cell_r), 12)
                ord_r = _canonical_cell_order(X_den[cell_r])
                add_r = cell_r[ord_r[np.linspace(0, len(cell_r) - 1, num=target_r, dtype=np.int64)]]
                u_r = np.unique(np.concatenate([lm_idx[lm_r], add_r.astype(int)])).astype(int)
                merged_r = u_r[_canonical_cell_order(X_den[u_r])]
                new_lm_list.append(merged_r)
                new_comp_lm.append(np.full(len(merged_r), cid_r, dtype=int))
            else:
                new_lm_list.append(lm_idx[lm_r])
                new_comp_lm.append(np.full(len(lm_r), cid_r, dtype=int))
        if did_refine:
            lm_idx = np.concatenate(new_lm_list).astype(int)
            comp_lm_ref = np.concatenate(new_comp_lm).astype(int)
            Z = X_den[lm_idx].astype(np.float64)
            M = len(lm_idx)
            # Compute local Berry-Harlim bandwidths within each coarse component in O(sum_c M_c^2).
            eps_a = np.full(M, eps_pilot, dtype=np.float64)
            d_loc_a = np.ones(M, dtype=np.float64)
            st_pil = nystrom_stream_stats(X_den, Z, eps_a, device=dev)
            for cid_r in range(n_comp):
                idx_r = np.where(comp_lm_ref == cid_r)[0]
                if len(idx_r) >= 3:
                    er, dr, _ = local_berry_harlim_bandwidths(
                        Z[idx_r], st_pil["mass"][idx_r], eps_pilot, sigma_mp2=sig_geom2, eps_hi_floor=gd["sigma_mp2"],
                    )
                    eps_a[idx_r] = er
                    d_loc_a[idx_r] = dr
            ord_ref = _canonical_cell_order(Z)
            lm_idx = lm_idx[ord_ref]
            Z = Z[ord_ref]
            eps_a = eps_a[ord_ref]
            d_loc_a = d_loc_a[ord_ref]
            D2 = cdist(Z, Z, metric="sqeuclidean")
            st = nystrom_stream_stats(
                X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev,
            )
            mass = st["mass"]
            argmax_lm = st["argmax_lm"]
            r2_a, r2_mat, K_sym, adj_local, comp_lm, n_comp, comp_cell = _build_tangent_graph_components(
                D2, eps_a, d_loc_a, argmax_lm,
            )

    # Empirical leave-self-kernel-out kernel-density reference z_sorted over all N cells (fitted landmarks & eps_a held fixed):
    # each landmark cell's own self-kernel contribution is exp(0) = 1.0, so subtracting 1.0
    # yields the exact leave-self-out density sum without dropping outermost greedy landmarks.
    z_ref = st["z_cell"].copy()
    z_ref[lm_idx] = np.maximum(z_ref[lm_idx] - 1.0, 0.0)
    z_sorted = np.sort(z_ref)

    components = []
    for cid in range(n_comp):
        lm_c = np.where(comp_lm == cid)[0]
        cell_c = np.where(comp_cell == cid)[0]
        Mc = len(lm_c)
        if Mc == 0 or len(cell_c) == 0:
            continue
        Zc = Z[lm_c]
        D2c = D2[np.ix_(lm_c, lm_c)]
        eps_c = eps_a[lm_c]
        Kc = K_sym[np.ix_(lm_c, lm_c)]
        r2_c = r2_mat[np.ix_(lm_c, lm_c)]
        adj_c = adj_local[np.ix_(lm_c, lm_c)]
        mc = mass[lm_c]
        mc = mc / (mc.sum() + 1e-30)
        eps_bar_c = float(np.average(eps_c, weights=mc))

        op_one = _compute_laplace_beltrami_op(Mc, D2c, Kc, r2_c, mc, eps_bar_c, adj_c=adj_c)
        # Subsample indices before indexing X_den[cell_c] to avoid O(N_c * r) full component copy
        if len(cell_c) >= 16:
            if len(cell_c) > 16384:
                sub_c_idx = _canonical_norm_subsample(X_den, cell_c, max_rows=16384, rank_seed=seed + cid)
                d_c = twonn_intrinsic_dim(X_den[sub_c_idx], seed=seed + cid)
            else:
                d_c = twonn_intrinsic_dim(X_den[cell_c], seed=seed + cid)
        else:
            d_c = float(np.median(d_loc_a[lm_c]))
        mu1 = float(op_one["mu"][1]) if Mc >= 2 and op_one["mu"][1] > 1e-12 else 1.0
        components.append({
            "cid": cid, "lm_idx": lm_c, "cell_idx": cell_c,
            "M_c": Mc, "N_c": len(cell_c), "Z_c": Zc, "D2_c": D2c,
            "eps_c": eps_c, "eps_bar": eps_bar_c, "mass_c": mc, "d_c": d_c,
            "K_c": Kc, "adj_local_c": adj_c, "op_one": op_one,
            "mu1": mu1,
        })

    vel_raw_lm = vel_par_lm = vel_raw_gram = None
    if velocity_prior is not None and st.get("velocity_lm") is not None and D > gd["r_gd"] and M >= 3:
        vel_raw_lm, vel_par_lm, vel_raw_gram = _stream_velocity_raw_subspace(
            X_den, Z, eps_a, st["raw_mass"], velocity_prior, gd["V_r"],
        )

    return {
        "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M, "device": dev,
        "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": d_loc_a,
        "mass": mass, "z_cell": st["z_cell"], "z_sorted": z_sorted, "argmax_lm": argmax_lm,
        "potency_lm": st.get("potency_lm"), "pot_cell_cnt": st.get("pot_cell_cnt"),
        "pot_cell_sum": st.get("pot_cell_sum"), "pot_cell_sq": st.get("pot_cell_sq"),
        "velocity_lm": st.get("velocity_lm"),
        "vel_raw_lm": vel_raw_lm, "vel_par_lm": vel_par_lm, "vel_raw_gram": vel_raw_gram,
        "rhos": st.get("rhos"), "t_slice_mass": st.get("t_slice_mass"), "uniq_t": st.get("uniq_t"), "tl_binned": st.get("tl_binned"),
        "time_cell_cnt": st.get("time_cell_cnt"), "time_cell_sum": st.get("time_cell_sum"),
        "time_cell_sq": st.get("time_cell_sq"),
        "comp_lm": comp_lm, "comp_cell": comp_cell, "n_components": len(components),
        "components": components,
    }


def _otsu_within_variance(t: np.ndarray, w: np.ndarray, var_t: float) -> float:
    """
    Exact minimal weighted within-group variance of a 1-D optimal 2-partition (Otsu/Ward)
    for a zero-mean coordinate ``t`` with normalized weights ``w`` (``sum(w) = 1``).
    Restricts splits to strict gaps ``t_{(k)} < t_{(k+1)}`` for exact permutation and
    sign-flip invariance even with duplicate coordinates.
    """
    ord_t = np.argsort(t, kind="mergesort")
    ts = t[ord_t]
    ws = w[ord_t]
    cw = np.cumsum(ws)[:-1]
    cwt = np.cumsum(ws * ts)[:-1]
    rem = 1.0 - cw
    ok = (cw > 1e-12) & (rem > 1e-12) & (ts[:-1] < ts[1:])
    if not np.any(ok):
        return var_t
    vb_max = float(np.max((cwt[ok] * cwt[ok]) / (cw[ok] * rem[ok])))
    return max(var_t - vb_max, 0.0)


def _fit_student_t_precision_weights(
    X: np.ndarray,
    mean0: np.ndarray,
    s0: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Exact shift-, scale-, orthogonal-rotation-, zero-padding-, and row-permutation-invariant
    ECME (Liu & Rubin, 1995) for a Satterthwaite-calibrated spherical Student-t scale mixture
    ``x_i = mu + tau_i^{-1/2} eps_i``, ``tau_i ~ Gamma(nu / 2, nu / 2)``, yielding posterior
    precision weights ``w_i = (nu + d_eff) / (nu + ||x_i - mu||^2 / s^2)``.

    Restricts ``nu >= 4.0``, the infimum/boundary of the finite-fourth-moment regime (``nu > 4``)
    required by Bai-Yin / Gavish-Donoho Marchenko-Pastur theory and John's sphericity
    influence variance, preventing extreme 1-5% heavy-tailed rare-gene spikes (e.g. Pearson
    residuals) from hijacking the spectral subspace while preventing a minority biological
    lineage from collapsing ``nu`` below 4. Returns ``None`` whenever the MLE reaches the
    Gaussian limit (``nu -> inf``), preserving Gaussian and sub-Gaussian inputs identically.
    """
    n, D = X.shape
    if n < 8 or D < 2:
        return None
    m0 = np.asarray(mean0, dtype=np.float64).ravel()
    Xc0 = X - m0
    r2_0 = np.einsum("ij,ij->i", Xc0, Xc0)
    if float(np.max(r2_0)) <= 1e-30:
        return None
    s_arr = np.asarray(s0, dtype=np.float64)
    if s_arr.size == 0 or float(s_arr[0]) <= 0.0:
        return None
    ev0 = s_arr[s_arr > 1e-12 * float(s_arr[0])] ** 2
    if ev0.size < 2:
        return None
    d_eff = max(float(np.sum(ev0) ** 2) / max(float(np.sum(ev0 * ev0)), 1e-30), 1.0)
    # Pre-center X once by m0 so ||mu_c|| stays O(std(X)) and inner r2 uses O(nD) dgemv without cancellation
    mu_c = np.mean(Xc0[r2_0 <= float(np.median(r2_0))], axis=0)
    r2 = np.maximum(r2_0 - 2.0 * (Xc0 @ mu_c) + float(mu_c @ mu_c), 0.0)
    s2 = max(float(np.median(r2)) / d_eff, 1e-30)
    nu_min = 4.0
    nu_max = 1e4
    log_lo = float(np.log(nu_min))
    log_hi = float(np.log(nu_max))
    nu = 10.0

    # Nested block-coordinate ECME: converge (mu, s2, nu) with O(nD) dgemv at fixed d_eff,
    # then refresh exact Satterthwaite d_eff = tr(S_w)^2 / ||S_w||_F^2 in an outer loop
    # (solves the identical fixed point with ~2-4 Gram evaluations instead of up to 200;
    # returns None with 0 Gram evaluations whenever the MLE reaches the Gaussian limit).
    for _ in range(20):
        w = np.ones(n, dtype=np.float64)
        tr1 = 0.0
        for _ in range(max_iter):
            delta = np.maximum(r2 / s2, 0.0)
            w = (nu + d_eff) / (nu + delta)
            sw = float(np.sum(w))
            if not np.isfinite(sw) or sw <= 1e-30:
                return None
            mu_c_new = (w @ Xc0) / sw
            r2_new = np.maximum(r2_0 - 2.0 * (Xc0 @ mu_c_new) + float(mu_c_new @ mu_c_new), 0.0)
            tr1 = float(np.sum(w * r2_new))
            if tr1 <= 1e-30:
                return None
            s2_new = max(tr1 / (float(n) * d_eff), 1e-30)
            d_new = np.maximum(r2_new / s2_new, 0.0)

            def _grad_nu(log_v: float) -> float:
                v = float(np.exp(log_v))
                return 0.5 * (
                    float(digamma(0.5 * (v + d_eff)))
                    - float(digamma(0.5 * v))
                    - float(np.mean(np.log1p(d_new / v)))
                    + float(np.mean((d_new - d_eff) / (v + d_new)))
                )

            if _grad_nu(log_hi) >= 0.0:
                return None
            if _grad_nu(log_lo) <= 0.0:
                nu_new = nu_min
            else:
                nu_new = float(np.exp(brentq(_grad_nu, log_lo, log_hi, xtol=1e-4)))

            conv_in = (
                abs(float(np.log(nu_new / nu))) < tol
                and abs(float(np.log(s2_new / s2))) < tol
            )
            mu_c, r2, s2, nu = mu_c_new, r2_new, s2_new, nu_new
            if conv_in:
                break

        Xw = (Xc0 - mu_c) * np.sqrt(w)[:, None]
        G = (Xw.T @ Xw) if n >= D else (Xw @ Xw.T)
        tr2 = float(np.sum(G * G))
        de_new = max((tr1 * tr1) / max(tr2, 1e-30), 1.0)
        if abs(de_new - d_eff) <= tol * d_eff:
            d_eff = de_new
            break
        s2 = max(tr1 / (float(n) * de_new), 1e-30)
        d_eff = de_new

    mu = m0 + mu_c
    w_final = (nu + d_eff) / (nu + np.maximum(r2 / s2, 0.0))
    if not np.all(np.isfinite(w_final)) or float(np.mean(w_final)) <= 1e-30:
        return None
    return mu, w_final


def _kde_valley_cuts_1d(
    t: np.ndarray,
    w: np.ndarray,
    h: float,
    alpha: float = 0.01,
    n_grid: int = 64,
) -> list[float]:
    """
    Shift-, scale-, sign-flip-, and permutation-invariant 1-D weighted KDE valley detector.

    Evaluates a Gaussian KDE with bandwidth ``h`` via symmetric linear binning onto ``n_grid``
    uniform knots across ``[min(t), max(t)]`` to locate strict local maxima, then prunes
    statistically unsupported valleys in O(P) step-down merges using the exact unbinned
    finite-sample sandwich z-test for ``f_h(peak) - f_h(valley) > 0`` (Bonferroni-corrected
    at level ``alpha`` across initial adjacent peak pairs).
    """
    if len(t) < 8 or not np.isfinite(h) or h <= 1e-30:
        return []
    w_max = float(np.max(w))
    if w_max <= 0.0:
        return []
    keep = w > 1e-9 * w_max
    tk = t[keep]
    wk = w[keep]
    sw = float(np.sum(wk))
    if len(tk) < 8 or sw <= 1e-30:
        return []
    wn = wk / sw
    lo = float(np.min(tk))
    hi = float(np.max(tk))
    span = hi - lo
    if span <= 1e-12:
        return []

    dx = span / float(n_grid - 1)
    u = np.clip((tk - lo) / dx, 0.0, float(n_grid - 1))
    idx0 = np.minimum(u.astype(np.int64), n_grid - 2)
    frac = u - idx0
    bw = np.bincount(idx0, weights=wn * (1.0 - frac), minlength=n_grid)
    bw += np.bincount(idx0 + 1, weights=wn * frac, minlength=n_grid)

    lags = np.arange(n_grid, dtype=np.float64) * (dx / h)
    kern_1d = np.exp(-0.5 * lags * lags)
    idx_g = np.arange(n_grid)
    dens = kern_1d[np.abs(idx_g[:, None] - idx_g[None, :])] @ bw

    peaks = np.flatnonzero((dens[1:-1] > dens[:-2]) & (dens[1:-1] > dens[2:])) + 1
    if len(peaks) < 2:
        return []

    grid = np.linspace(lo, hi, n_grid)
    n_val0 = max(len(peaks) - 1, 1)
    z_crit = float(norm.isf(alpha / float(n_val0)))
    wn2 = wn * wn
    inv_h = 1.0 / h

    # Precompute exact unbinned kernel rows for all initial peaks & valleys in one vectorized pass
    init_v = []
    for k in range(len(peaks) - 1):
        pL, pR = int(peaks[k]), int(peaks[k + 1])
        seg = dens[pL:pR + 1]
        vc = np.flatnonzero(seg == float(np.min(seg)))
        init_v.append(pL + int(vc[len(vc) // 2]))
    uniq_g = np.unique(np.concatenate([peaks, np.asarray(init_v, dtype=np.int64)]))
    d_all = (grid[uniq_g, None] - tk[None, :]) * inv_h
    K_init = np.exp(-0.5 * d_all * d_all)
    k_cache = {int(g_i): K_init[j] for j, g_i in enumerate(uniq_g)}

    def _krow(g_idx: int) -> np.ndarray:
        row = k_cache.get(g_idx)
        if row is None:
            dg = (grid[g_idx] - tk) * inv_h
            row = np.exp(-0.5 * dg * dg)
            k_cache[g_idx] = row
        return row

    def _pair_z(pL: int, pR: int) -> float:
        seg = dens[pL:pR + 1]
        vc = np.flatnonzero(seg == float(np.min(seg)))
        v_idx = pL + int(vc[len(vc) // 2])
        kV = _krow(v_idx)
        gL = _krow(pL) - kV
        dL = float(np.dot(wn, gL))
        zL = dL / float(np.sqrt(max(float(np.dot(wn2, (gL - dL) ** 2)), 1e-30)))
        gR = _krow(pR) - kV
        dR = float(np.dot(wn, gR))
        zR = dR / float(np.sqrt(max(float(np.dot(wn2, (gR - dR) ** 2)), 1e-30)))
        return min(zL, zR)

    cur_p = [int(p) for p in peaks]
    pair_zs = [_pair_z(cur_p[k], cur_p[k + 1]) for k in range(len(cur_p) - 1)]
    while len(cur_p) >= 2:
        mid = 0.5 * (n_grid - 1)
        best_idx = 0
        best_z = pair_zs[0]
        best_md = abs(0.5 * (cur_p[0] + cur_p[1]) - mid)
        for k in range(1, len(pair_zs)):
            zk = pair_zs[k]
            mdk = abs(0.5 * (cur_p[k] + cur_p[k + 1]) - mid)
            if zk < best_z - 1e-12 or (abs(zk - best_z) <= 1e-12 and mdk > best_md + 1e-12):
                best_z = zk
                best_idx = k
                best_md = mdk
        if best_z >= z_crit:
            break
        pL, pR = cur_p[best_idx], cur_p[best_idx + 1]
        if abs(dens[pL] - dens[pR]) <= 1e-12 * max(dens[pL], dens[pR]):
            mid = 0.5 * (n_grid - 1)
            drop_idx = best_idx if abs(pL - mid) >= abs(pR - mid) else (best_idx + 1)
        else:
            drop_idx = best_idx if dens[pL] < dens[pR] else (best_idx + 1)
        cur_p.pop(drop_idx)
        if drop_idx == 0:
            pair_zs.pop(0)
        elif drop_idx == len(cur_p):
            pair_zs.pop()
        else:
            pair_zs.pop(drop_idx)
            pair_zs[drop_idx - 1] = _pair_z(cur_p[drop_idx - 1], cur_p[drop_idx])

    if len(cur_p) < 2:
        return []
    cuts: list[float] = []
    for pL, pR in zip(cur_p[:-1], cur_p[1:]):
        seg = dens[pL:pR + 1]
        vc = np.flatnonzero(seg == float(np.min(seg)))
        cuts.append(float(0.5 * (grid[pL + int(vc[0])] + grid[pL + int(vc[-1])])))
    return cuts


def _filter_gaussian_tail_cuts_1d(
    t: np.ndarray,
    w: np.ndarray,
    cuts: list[float],
    h: float,
    sig2: float,
    alpha: float = 0.01,
) -> list[float]:
    """
    Exact Gaussian-tail bridge gate for certified 1-D KDE valleys.

    Under a null mixture of isotropic Gaussians with deconvolved axial variance ``sig2``
    and no continuous bridge between modes, the exact expected Gaussian-KDE density at a
    valley ``c`` (convolved variance ``v_tot = sig2 + h^2``) is
    ``f_gauss(c) = sum_m W_m * N(c; mu_m, v_tot)``. Retain only valleys whose unbinned
    KDE density ``f_h(c)`` is statistically consistent with this empty Gaussian overlap
    tail (one-sided Bonferroni sandwich z-test at level ``alpha``), rejecting valleys
    populated by excess continuous bridge cells.
    """
    n_cuts = len(cuts)
    if n_cuts < 2 or not np.isfinite(sig2) or sig2 <= 0.0 or not np.isfinite(h) or h <= 1e-30:
        return []
    v_tot = sig2 + h * h
    inv_norm_g = 1.0 / float(np.sqrt(2.0 * np.pi * v_tot))
    inv_norm_k = 1.0 / (float(np.sqrt(2.0 * np.pi)) * h)
    bins = np.searchsorted(cuts, t)
    n_modes = n_cuts + 1
    wm = np.zeros(n_modes, dtype=np.float64)
    mum = np.zeros(n_modes, dtype=np.float64)
    for b in range(n_modes):
        mk = bins == b
        wb = float(np.sum(w[mk]))
        wm[b] = wb
        if wb > 1e-12:
            mum[b] = float(np.dot(w[mk] / wb, t[mk]))

    cuts_arr = np.asarray(cuts, dtype=np.float64)
    K_c = np.exp(-0.5 * ((cuts_arr[:, None] - t[None, :]) / h) ** 2) * inv_norm_k
    f_obs = K_c @ w
    w2 = w * w
    se_obs = np.sqrt(np.maximum(((K_c - f_obs[:, None]) ** 2) @ w2, 1e-30))
    f_exp = (np.exp(-0.5 * ((cuts_arr[:, None] - mum[None, :]) ** 2) / v_tot) @ wm) * inv_norm_g
    z_crit = float(norm.isf(alpha / float(n_cuts)))
    return [float(cuts[k]) for k in range(n_cuts) if float(f_obs[k] - f_exp[k]) <= z_crit * float(se_obs[k])]


def _per_mode_otsu_variance(
    t: np.ndarray,
    w: np.ndarray,
    cuts: list[float],
    g_den: float,
) -> float:
    """
    Weighted within-mode axial variance after partitioning ``t`` at certified density valleys
    ``cuts``, applying the exact Gaussian-calibrated Otsu-2 bound inside each mode so any
    remaining merged pair is capped while unimodal modes preserve their within-mode spread.
    """
    bins = np.searchsorted(cuts, t)
    tot = 0.0
    for b in range(len(cuts) + 1):
        mk = bins == b
        wb = float(np.sum(w[mk]))
        if wb > 1e-12:
            tb = t[mk]
            wnb = w[mk] / wb
            mb = float(np.dot(wnb, tb))
            vb = max(float(np.dot(wnb, (tb - mb) ** 2)), 0.0)
            if vb > 1e-30 and len(tb) >= 2:
                vwb = _otsu_within_variance(tb - mb, wnb, vb)
                vb_eff = min(vb, vwb / g_den)
            else:
                vb_eff = vb
            tot += wb * vb_eff
    return tot


def _local_sphericity_ratio(
    A: np.ndarray,
    sigma_mp_raw2: float = 0.0,
    n_ref: int = 1024,
    n_ctr: int = 256,
    sample_weight: np.ndarray | None = None,
) -> float:
    """
    Scale-, shift-, rotation-, and permutation-invariant Benjamini-Hochberg (FDR <= 0.01)
    lower confidence bound of leave-one-out Gauss-Weierstrass local John sphericity, divided
    by the exact Kantorovich-orthant supremum ``U_K = 1 / (pi * (pi - 2))``.

    Values ``<= 1.0`` indicate that no probe center rejects the composite null ``U_i <= U_K``
    under BH step-up at level ``0.01`` (equivalently ``min_k p_{(k)} * m / k >= 0.01``).

    Every analytical scale and constant is derived from closed-form null theory:
      1. **Hessian normal-scale bandwidth** (Chacon, Duong & Wand, 2011, ``r = 2`` matching
         Tweedie's local log-density Hessian ``(C - h^2 I) / h^4``):
         ``h_ns = (4 / (d + 6))^{1/(d+8)} * n_ref_eff^{-1/(d+8)}``, combined in quadrature with
         the exact filament-vs-orthant noise resolution variance ``(2 / (pi - 2)) * sigma_eff^2``
         (where ``1 + h^2 / sigma^2 = pi / (pi - 2)``) and widened via geometric bisection only
         when fewer than 4 probe centers satisfy ``n_eff >= max(d + 2, 10)``.
      2. **Gaussian-calibrated Otsu top-axis deflation**: for any univariate ``N(0, sigma^2)``
         (including a uniform 1-D filament weighted by a Gaussian kernel), the optimal 1-D
         2-split achieves ``sigma_W^2 / sigma^2 = 1 - 2 / pi``. Replacing the leading simple
         eigenvalue with ``min(lambda_1, sigma_W^2 / (1 - 2 / pi))`` leaves unimodal Gaussian
         filaments unchanged while capping any 2-component isotropic Gaussian mixture (at any
         separation or mixing weight) at ``lambda_1_tilde / lambda_2 <= pi / (pi - 2)``, hence
         ``U_eff <= U_K`` by Kantorovich's inequality.
      3. **Exact hybrid sampling variance**: combines the degenerate isotropic (``U = 0``)
         second-order variance ``(4(d-1)/(d+2)) * ((sum p_j^2)^2 - sum p_j^4)`` in quadrature
         with the first-order Frechet influence-function (sandwich) variance ``sum (w_j psi_j)^2``
         for ``psi_j = (2d / tr(C)^2) * (r_j^T C r_j - (tr(C^2) / tr(C)) * ||r_j||^2)``, which
         captures the exact ``O(1 / n_eff)`` variance on the composite null boundary ``U = U_K``.
      4. **Optional Student-t precision weights** (``sample_weight``): preserves exact unwarped
         point coordinates while downweighting extreme heavy-tailed outliers in ``rms_c``,
         ``n_ref_eff``, and kernel weights ``W_ij = w_j * exp(-||z_i - z_j||^2 / (2 h^2))``.
    """
    N, d = A.shape
    min_neff = max(d + 2, 10)
    if d < 2 or N < min_neff + 2:
        return 0.0

    r2_all = np.einsum("ij,ij->i", A, A)
    if sample_weight is not None:
        wn = np.asarray(sample_weight, dtype=np.float64).ravel()
        wm = float(np.mean(wn))
        if wn.shape[0] != N or not np.isfinite(wm) or wm <= 1e-30:
            return 0.0
        wn = wn / wm
        rms_c = float(np.sqrt(np.mean(wn * r2_all) / float(d)))
    else:
        wn = None
        rms_c = float(np.sqrt(np.mean(r2_all) / float(d)))
    if not np.isfinite(rms_c) or rms_c <= 0.0:
        return 0.0
    Z = A / rms_c
    zero_mean = np.zeros((1, d), dtype=np.float64)

    if N > n_ref:
        idx_r = _canonical_norm_subsample(Z, None, max_rows=n_ref, mean=zero_mean)
        Zr = Z[idx_r]
        wr = None if wn is None else wn[idx_r]
    else:
        Zr = Z
        wr = wn
    nr = int(Zr.shape[0])
    ci = (
        _canonical_norm_subsample(Zr, None, max_rows=n_ctr, mean=zero_mean)
        if nr > n_ctr
        else np.arange(nr, dtype=np.int64)
    )
    nc = int(len(ci))

    D2 = cdist(Zr[ci], Zr, metric="sqeuclidean")
    D2[np.arange(nc), ci] = np.inf
    fin = D2[np.isfinite(D2)]
    if fin.size == 0 or float(np.max(fin)) <= 0.0:
        return 0.0

    nr_eff = float(nr) if wr is None else max(float(np.sum(wr) ** 2) / max(float(np.sum(wr * wr)), 1e-30), 1.0)
    h_ns = ((4.0 / float(d + 6)) ** (1.0 / float(d + 8))) * (nr_eff ** (-1.0 / float(d + 8)))
    sig_eff2 = float(max(sigma_mp_raw2, 0.0)) / max(rms_c * rms_c, 1e-30)
    c_res = 2.0 / (float(np.pi) - 2.0)
    h2 = h_ns * h_ns + c_res * sig_eff2

    def _kernel_neff(bw2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        W_k = np.exp(-0.5 * D2 / bw2)
        if wr is not None:
            W_k *= wr[None, :]
        sw_k = W_k.sum(axis=1)
        sw2_k = np.einsum("ij,ij->i", W_k, W_k)
        return W_k, sw_k, sw2_k, (sw_k * sw_k) / np.maximum(sw2_k, 1e-30)

    W, sw, sw2, neff = _kernel_neff(h2)
    h2_use = h2
    if int(np.count_nonzero(neff >= float(min_neff))) < 4:
        lo = h2
        # At bw2 = max(D2), Gaussian kernel factors lie in [exp(-0.5), 1].
        hi = max(h2, float(np.max(fin)))
        for _ in range(16):
            mid = float(np.sqrt(lo * hi))
            if int(np.count_nonzero(_kernel_neff(mid)[3] >= float(min_neff))) < 4:
                lo = mid
            else:
                hi = mid
        h2_use = hi
        W, sw, sw2, neff = _kernel_neff(hi)

    valid = neff >= float(min_neff)
    nv = int(valid.sum())
    if nv < 4:
        return 0.0

    gauss_within = 1.0 - 2.0 / float(np.pi)
    u_orthant = 1.0 / (float(np.pi) * (float(np.pi) - 2.0))
    dm1 = float(d - 1)
    df_fac = 4.0 * dm1 / float(d + 2)

    Wv = W[valid] / sw[valid, None]
    w2_sum = sw2[valid] / (sw[valid] * sw[valid])
    mu = Wv @ Zr
    ci_v = ci[valid]
    D2_v = D2[valid]

    z_vals = []
    u_exc = []
    sd_vals = []
    for i in range(nv):
        wi = Wv[i]
        diff = Zr - mu[i]
        C = (diff * wi[:, None]).T @ diff
        ev, evec = np.linalg.eigh(C)
        tr1 = float(np.sum(ev))
        if tr1 <= 1e-30:
            continue
        tr2 = float(np.sum(ev * ev))
        r2 = np.einsum("ij,ij->i", diff, diff)
        p = (wi * r2) / tr1
        sp2 = float(np.dot(p, p))
        sp4 = float(np.sum((p * p) ** 2))
        e_u = dm1 * sp2 / max(1.0 - float(w2_sum[i]), 0.5)
        var_0 = df_fac * max(sp2 * sp2 - sp4, 0.0)
        dcd = np.einsum("ij,ij->i", diff @ C, diff)
        psi = (2.0 * float(d) / (tr1 * tr1)) * (dcd - (tr2 / tr1) * r2)
        var_lin = float(np.sum((wi * psi) ** 2))
        sd_u = float(np.sqrt(max(var_0 + var_lin, 1e-30)))

        ev_eff = ev.copy()
        lam1 = float(ev[-1])
        lam2 = float(ev[-2])
        if lam1 - lam2 > 1e-12 * max(lam1, 1e-30):
            u1 = evec[:, -1]
            t_ax = diff @ u1
            w2s = float(w2_sum[i])
            g_den = max(gauss_within - w2s, 0.5 * gauss_within)
            vw = _otsu_within_variance(t_ax, wi, lam1)
            b0 = min(lam1, vw / g_den)
            # Exact global minimizer of John's sphericity U w.r.t. lam1 prevents reverse-pancake inflation
            s1_rem = float(np.sum(ev[:-1]))
            l1_floor = float(np.sum(ev[:-1] * ev[:-1])) / s1_rem if s1_rem > 1e-30 else lam2
            ev_eff[-1] = max(l1_floor, b0)
            tr1_b = float(np.sum(ev_eff))
            tr2_b = float(np.sum(ev_eff * ev_eff))
            if (float(d) * tr2_b / max(tr1_b * tr1_b, 1e-30) - 1.0) - e_u > u_orthant:
                # Transverse-tube KDE valley detection along u1 (removes axial Gaussian attenuation
                # while keeping curved/branching orthogonal structure localized to the tangent tube).
                t_ctr = (Zr - Zr[ci_v[i]]) @ u1
                d2_perp = np.maximum(D2_v[i] - t_ctr * t_ctr, 0.0)
                w_tube = np.exp(-0.5 * d2_perp / h2_use)
                if wr is not None:
                    w_tube *= wr
                sw_t = float(np.sum(w_tube))
                sw2_t = float(np.sum(w_tube * w_tube))
                if sw_t > 1e-30:
                    w_tube_n = w_tube / sw_t
                    ne_t = (sw_t * sw_t) / max(sw2_t, 1e-30)
                else:
                    w_tube_n = wi
                    ne_t = 1.0 / max(w2s, 1e-12)
                h_1d = ((4.0 / (3.0 * max(ne_t, 2.0))) ** 0.2) * float(np.sqrt(max(lam2, 1e-30)))
                cuts = _kde_valley_cuts_1d(t_ax, w_tube_n, h_1d, alpha=0.01)
                if len(cuts) >= 2:
                    # Exact Gaussian deconvolution of transverse variance under exp(-d_perp^2 / (2*h2_use)):
                    # lam2 = sig2 * h2_use / (sig2 + h2_use) => sig2 = lam2 * h2_use / (h2_use - lam2).
                    denom_dc = h2_use - lam2
                    if denom_dc > 1e-30 * h2_use:
                        sig2_dc = lam2 * h2_use / denom_dc
                        cuts = _filter_gaussian_tail_cuts_1d(t_ax, w_tube_n, cuts, h_1d, sig2_dc, alpha=0.01)
                    else:
                        cuts = []
                if len(cuts) >= 2:
                    vw_m = _per_mode_otsu_variance(t_ax, wi, cuts, g_den)
                    ev_eff[-1] = min(lam1, max(l1_floor, min(b0, vw_m)))
        tr1_e = float(np.sum(ev_eff))
        tr2_e = float(np.sum(ev_eff * ev_eff))
        u_eff = float(d) * tr2_e / max(tr1_e * tr1_e, 1e-30) - 1.0

        ue = u_eff - e_u
        u_exc.append(ue)
        sd_vals.append(sd_u)
        z_vals.append((ue - u_orthant) / sd_u)

    m = len(z_vals)
    if m < 4:
        return 0.0
    z_arr = np.asarray(z_vals, dtype=np.float64)
    u_arr = np.asarray(u_exc, dtype=np.float64)
    s_arr = np.asarray(sd_vals, dtype=np.float64)
    ord_z = np.argsort(z_arr)[::-1]
    z_bh = norm.isf(0.01 * np.arange(1, m + 1, dtype=np.float64) / float(m))
    return float(np.max((u_arr[ord_z] - z_bh * s_arr[ord_z]) / u_orthant))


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
    st_res = test_component_static_null(
        Xr, {"M_c": max(n, 16)}, seed=seed,
    )
    return {
        "is_null": bool(st_res["is_static"]),
        "poisson_mp_ratio": mp_ratio,
        "counts_coupling_z": z_rv,
    }


def test_component_static_null(
    X_orig_c,
    comp: dict,
    has_significant_h1: bool = False,
    has_significant_flux: bool = False,
    seed: int = 0,
    counts=None,
    counts_idx: np.ndarray | None = None,
) -> dict:
    """
    Minimal unified static-null abstention test with 3 orthogonal statistical exits
    (plus structural size and zero-variance domain guards):

      1. ``gaussian_null_bic``: affine-invariant unimodal Gaussian null in the whitened
         Gavish-Donoho subspace ``Y`` (Schwarz BIC on Jarque-Bera + Mahalanobis radial
         variance + 4th-order spherical-harmonic U-statistic, guarded for ``r >= 2`` by
         whitened local sphericity ``sph_y <= 1.0`` so symmetric stars and crosses cannot
         falsely abstain).
      2. ``locally_isotropic_null``: Gauss-Weierstrass local John sphericity against the exact
         Kantorovich-orthant supremum ``1 / (pi * (pi - 2))`` in the unwhitened (or Student-t
         precision-weighted for heavy-tailed inputs) subspace ``U_loc``.
      3. ``poisson_compositional_null``: count-matrix UMI depth-artifact test
         (Bandeira-van Handel + TW1 truncated Pearson residual bulk + depth-residualized Haar
         RV coupling) when ``counts`` are supplied.
    """
    if has_significant_h1 or has_significant_flux:
        return {"is_static": False, "reason": "h1_or_flux", "static_exit": "none", "delta_bic": 100.0}

    N_c = X_orig_c.shape[0]
    if N_c < 4 or comp["M_c"] < 3:
        return {"is_static": True, "reason": "degenerate_size", "static_exit": "degenerate_size", "delta_bic": -10.0}

    if N_c > 16384:
        sub_idx = _canonical_norm_subsample(X_orig_c, None, max_rows=16384)
        X_sub = _read_rows_dense(X_orig_c, sub_idx, dtype=np.float64)
        c_sub_idx = None if counts_idx is None else np.asarray(counts_idx, dtype=np.int64)[sub_idx]
        if counts is not None and counts_idx is None:
            c_sub_idx = sub_idx
    else:
        X_sub = _read_rows_dense(X_orig_c, slice(0, N_c), dtype=np.float64)
        c_sub_idx = counts_idx

    gd_c = gavish_donoho_denoise(X_sub, max_rows=X_sub.shape[0], seed=seed, device="cpu")
    rb_c = gd_c["rank_branch"]
    r_gd = gd_c.get("r_subspace", gd_c["r_gd"])
    Xc = X_sub - gd_c["mean"]
    U_sig = Xc @ gd_c["V_r"] if r_gd > 0 else np.empty((X_sub.shape[0], 0), dtype=np.float64)
    std_sig = np.std(U_sig, axis=0) if U_sig.shape[1] > 0 else np.zeros(0, dtype=np.float64)
    keep = std_sig > 1e-10 * (float(np.max(std_sig)) + 1e-12) if std_sig.size > 0 else np.zeros(0, dtype=bool)
    if r_gd == 0 or gd_c["rms_scale"] <= 0.0 or not np.any(keep):
        exit_lbl = "zero_diameter"
        return {
            "is_static": True, "reason": exit_lbl,
            "static_exit": exit_lbl, "rank_branch": rb_c, "delta_bic": -10.0,
        }

    Y_sig = U_sig[:, keep] / std_sig[keep]
    r_eff = Y_sig.shape[1]
    n_obs = float(len(Y_sig))

    # Exit 1: Affine-invariant unimodal Gaussian null (chi^2_{2r} Jarque-Bera + chi^2_1 radial variance
    # + 4th-order spherical harmonic degenerate U-statistic on S^{r-1}, guarded for r >= 2 by whitened
    # local sphericity so symmetric stars/crosses cannot falsely abstain).
    skew = np.mean(Y_sig ** 3, axis=0)
    ex_kurt = np.mean(Y_sig ** 4, axis=0) - 3.0
    t_jb = float(np.sum((n_obs / 6.0) * (skew ** 2 + 0.25 * (ex_kurt ** 2))))

    r2 = np.sum(Y_sig ** 2, axis=1)
    t_rad = float((n_obs / (8.0 * float(r_eff) ** 2 + 48.0 * float(r_eff))) * ((float(np.var(r2)) - 2.0 * float(r_eff)) ** 2))

    # Exact rotation-invariant 4th-order spherical harmonic degenerate U-statistic on S^{r-1} (r >= 2):
    # E[(u_1.u_2)^4] = 3 / (r*(r+2)), Var = (2/(n_s*(n_s-1))) * (105/(r*(r+2)*(r+4)*(r+6)) - E^2).
    t_sph4 = 0.0
    dof_bic = 2 * r_eff + 1
    if r_eff >= 2 and len(Y_sig) >= 16:
        n_s = min(len(Y_sig), 512)
        if len(Y_sig) > n_s:
            ord_y = _canonical_cell_order(Y_sig)
            Y_s = Y_sig[ord_y[np.linspace(0, len(Y_sig) - 1, num=n_s, dtype=np.int64)]]
        else:
            Y_s = Y_sig
        U_s = Y_s / np.maximum(np.linalg.norm(Y_s, axis=1, keepdims=True), 1e-12)
        G_s = U_s @ U_s.T
        g4 = (float(np.sum(G_s ** 4)) - float(n_s)) / float(n_s * (n_s - 1))
        rf = float(r_eff)
        e4 = 3.0 / (rf * (rf + 2.0))
        e8 = 105.0 / (rf * (rf + 2.0) * (rf + 4.0) * (rf + 6.0))
        var_g4 = max((2.0 / float(n_s * (n_s - 1))) * (e8 - e4 * e4), 1e-30)
        t_sph4 = float(((g4 - e4) ** 2) / var_g4)
        dof_bic = 2 * r_eff + 2

    delta_bic = (t_jb + t_rad + t_sph4) - float(dof_bic) * float(np.log(max(n_obs, 2.0)))

    sph_y: float | None = _local_sphericity_ratio(Y_sig) if (delta_bic <= 0.0 and r_eff >= 2) else None
    if delta_bic <= 0.0 and (sph_y is None or sph_y <= 1.0):
        return {
            "is_static": True, "reason": "gaussian_null_bic",
            "static_exit": "gaussian_null_bic", "rank_branch": rb_c,
            "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
            "local_sphericity_ratio": round(float(0.0 if sph_y is None else sph_y), 4),
        }

    # Exit 2: Locally isotropic non-Gaussian null (robustified via nu >= 4 Student-t ECME when heavy-tailed).
    w_kern: np.ndarray | None = None
    t_fit = _fit_student_t_precision_weights(X_sub, gd_c["mean"], gd_c["s"])
    if t_fit is not None:
        mu_t, w_loc = t_fit
        Xc_loc = X_sub - mu_t
        X_wt = Xc_loc * np.sqrt(w_loc / float(np.mean(w_loc)))[:, None]
        gd_loc = gavish_donoho_denoise(X_wt, max_rows=X_wt.shape[0], seed=seed, device="cpu")
        if gd_loc.get("r_subspace", gd_loc["r_gd"]) > 0 and gd_loc["rms_scale"] > 0.0:
            U_sig_loc = Xc_loc @ gd_loc["V_r"]
            U_loc = U_sig_loc
            V_extra = gd_loc.get("V_extra")
            if V_extra is not None and V_extra.shape[1] > 0:
                U_loc = np.hstack([U_loc, Xc_loc @ V_extra])
            std_loc = np.std(U_loc, axis=0)
            U_loc = U_loc[:, std_loc > 1e-10 * (float(np.max(std_loc)) + 1e-12)]
            w_kern = np.minimum(w_loc, 1.0)
        else:
            return {
                "is_static": True, "reason": "locally_isotropic_null",
                "static_exit": "locally_isotropic_null", "rank_branch": rb_c,
                "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
                "local_sphericity_ratio": 0.0,
            }
    else:
        gd_loc = gd_c
        U_sig_loc = U_sig[:, keep]
        V_extra = gd_c.get("V_extra")
        U_loc = U_sig_loc
        if V_extra is not None and V_extra.shape[1] > 0:
            U_loc = np.hstack([U_loc, Xc @ V_extra])
            std_loc = np.std(U_loc, axis=0)
            U_loc = U_loc[:, std_loc > 1e-10 * float(np.max(std_loc))]

    s_all = gd_loc.get("s")
    s_top = float(s_all[0]) if (s_all is not None and len(s_all) > 0) else 0.0
    r_nz = int(np.sum(s_all > 1e-12 * s_top)) if s_top > 0.0 else 0
    has_mp_tail = (r_nz - int(gd_loc.get("r_gd", 0))) >= 3 and int(gd_loc.get("r_mp", 0)) > 0
    sig_raw2 = (
        float(max(gd_loc.get("sigma_mp2", 0.0), 0.0)) * (float(gd_loc.get("rms_scale", 0.0)) ** 2)
        if has_mp_tail
        else 0.0
    )
    sph_u = (
        _local_sphericity_ratio(U_loc, sigma_mp_raw2=sig_raw2, sample_weight=w_kern)
        if U_loc.shape[1] >= 2
        else np.inf
    )
    if sph_u <= 1.0:
        if w_kern is not None:
            sw_k = max(float(np.sum(w_kern)), 1e-30)
            mu_yl = (w_kern @ U_sig_loc) / sw_k
            d_yl = U_sig_loc - mu_yl
            std_yl = np.sqrt(np.maximum((w_kern @ (d_yl * d_yl)) / sw_k, 0.0))
            keep_yl = std_yl > 1e-10 * (float(np.max(std_yl)) + 1e-12)
            sph_y_eval: float | None = (
                _local_sphericity_ratio(d_yl[:, keep_yl] / std_yl[keep_yl], sample_weight=w_kern)
                if int(np.count_nonzero(keep_yl)) >= 2
                else None
            )
        else:
            if sph_y is None and r_eff >= 2:
                sph_y = _local_sphericity_ratio(Y_sig)
            sph_y_eval = sph_y
        if sph_y_eval is None or sph_y_eval <= 1.0:
            sph_low = sph_u if sph_y_eval is None else max(sph_u, sph_y_eval)
            return {
                "is_static": True, "reason": "locally_isotropic_null",
                "static_exit": "locally_isotropic_null", "rank_branch": rb_c,
                "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
                "local_sphericity_ratio": round(float(sph_low), 4),
            }
        sph_rep = max(sph_u, sph_y_eval)
    else:
        sph_rep = sph_u if (sph_y is None or not np.isfinite(sph_u)) else max(sph_u, sph_y)

    # Exit 3: Orthogonal count-matrix Poisson compositional depth-null test.
    if counts is not None:
        p_null = _is_poisson_compositional_null(X_sub, counts, counts_idx=c_sub_idx, seed=seed)
        if p_null.get("is_null", False):
            return {
                "is_static": True, "reason": "poisson_compositional_null",
                "static_exit": "poisson_compositional_null", "rank_branch": rb_c,
                "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
                "local_sphericity_ratio": round(float(sph_rep), 4) if np.isfinite(sph_rep) else None,
                "poisson_mp_ratio": round(float(p_null["poisson_mp_ratio"]), 4),
            }

    return {
        "is_static": False, "reason": "structured_manifold",
        "static_exit": "none", "rank_branch": rb_c,
        "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
        "local_sphericity_ratio": round(float(sph_rep), 4) if np.isfinite(sph_rep) else None,
    }
