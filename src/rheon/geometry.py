"""
Canonical mesoscopic geometry engine for Rheon v0.4.1.

Provides O(N * M) streaming CPU and CUDA primitives with zero tuning knobs:
- Chunked float64 centering + RMS scale normalization
- Gavish-Donoho (2014/2017) Marchenko-Pastur optimal Frobenius singular-value shrinkage
- TWO-NN Pareto MLE intrinsic dimension estimation
- Block-batched self-stopping RPCholesky landmark covering
- Berry-Harlim (2016) local bandwidths and chi^2_d tangent balls
- Lazy Coifman-Lafon (alpha = 1) Laplace-Beltrami operator
- Exact chi^2_{2r+1} Schwarz BIC unimodal Gaussian-null abstention
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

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


def gavish_donoho_omega(beta: float) -> float:
    """Published cubic approximation to the Gavish-Donoho (2014) optimal hard threshold omega(beta)."""
    b = float(np.clip(beta, 1e-6, 1.0))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


def marchenko_pastur_median_approx(beta: float) -> float:
    """Marchenko-Pastur bulk median mu_beta via exact analytical CDF inversion."""
    b = float(np.clip(beta, 1e-6, 1.0))
    r = float(np.sqrt(b))

    def _cdf_residual(t: float) -> float:
        # Substitution x = 1 + b - 2*r*cos(t) maps [lam_minus, lam_plus] onto [0, pi].
        a = np.arctan2((1.0 + r) * np.sin(0.5 * t), (1.0 - r) * np.cos(0.5 * t))
        return float((1.0 + b) * t + 2.0 * r * np.sin(t) - 2.0 * (1.0 - b) * a - np.pi * b)

    t_med = float(brentq(_cdf_residual, 0.0, np.pi))
    return float(1.0 + b - 2.0 * r * np.cos(t_med))


def gavish_donoho_denoise(
    X: np.ndarray,
    max_rows: int = 16384,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    Gavish-Donoho (2014/2017) Marchenko-Pastur optimal Frobenius singular-value shrinkage
    with chunked float64 centering and internal RMS scale normalization.

    Returns dict with ``r_gd`` (retained subspace rank ``V_r.shape[1]``), ``r_mp``
    (raw Marchenko-Pastur spike count above ``tau_gd``), and ``r_subspace``.
    """
    X = np.asarray(X)
    N, D = X.shape
    mean = np.zeros((1, D), dtype=np.float64)
    chunk = 65536
    for s0 in range(0, N, chunk):
        mean += X[s0 : min(N, s0 + chunk)].sum(axis=0, keepdims=True, dtype=np.float64)
    mean /= max(N, 1)

    if N > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=max_rows, replace=False)
        Xs_raw = X[idx].astype(np.float64) - mean
    else:
        Xs_raw = X.astype(np.float64) - mean

    rms_scale = float(np.sqrt(np.mean(np.sum(Xs_raw * Xs_raw, axis=1))))
    mean_norm = float(np.linalg.norm(mean))
    if not np.isfinite(rms_scale) or rms_scale <= 1e-11 * max(1.0, mean_norm):
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": 0.0, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": np.zeros(min(N, D)), "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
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

    s_top = float(s[0]) if len(s) > 0 else 0.0
    if s_top <= 0.0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
        }

    # Restrict to the exact nonzero-variance support subspace first (making zero-column padding
    # an exact isometry with bit-identical output!).
    nz_mask = s > 1e-12 * s_top
    s_nz = s[nz_mask]
    r_nz = int(len(s_nz))
    if r_nz == 0:
        return {
            "X_den": np.zeros((N, 1), dtype=np.float64),
            "mean": mean, "rms_scale": rms_scale, "V_r": np.eye(D, 1), "shrink": np.zeros(1),
            "s": s, "r_gd": 0, "r_mp": 0, "r_subspace": 0,
            "sigma_mp2": 0.0, "tau_gd": 0.0,
        }

    # Exact Gavish-Donoho bulk edge over the nonzero support singular values s_nz.
    beta = float(min(m, r_nz)) / float(max(m, r_nz))
    s_med = float(np.median(s_nz))
    omega = gavish_donoho_omega(beta)
    tau_gd = omega * s_med
    r_gd = int(np.sum(s_nz > tau_gd))
    mu_b = marchenko_pastur_median_approx(beta)
    sigma_mp = s_med / (np.sqrt(max(m, r_nz) * mu_b) + 1e-12)
    sigma_mp2 = float(sigma_mp ** 2)

    if r_gd == 0:
        # No low-rank covariance spikes above the isotropic Marchenko-Pastur bulk:
        # retain all r_nz support directions unshrunk and let the single unified Schwarz BIC
        # Gaussian-null law in test_component_static_null govern abstention identically on all paths.
        # Keep r_gd == r_nz (retained subspace rank) for downstream projection callers, while
        # exposing r_mp == 0 for the raw Marchenko-Pastur spike count.
        V_r = V[:, :r_nz]
        shrink = np.ones(r_nz, dtype=np.float64)
        proj = V_r / rms_scale
        X_den = _project_linear_streaming(X, mean, proj, device=device)
        return {
            "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
            "s": s, "r_gd": r_nz, "r_mp": 0, "r_subspace": r_nz,
            "sigma_mp2": 0.0, "tau_gd": float(tau_gd),
        }

    n_big = float(max(m, r_nz))
    y = s[:r_gd] / (np.sqrt(n_big) * sigma_mp + 1e-12)
    disc = np.maximum((y ** 2 - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
    y_shrunk = np.sqrt(disc) / (y + 1e-12)
    shrink = np.clip(y_shrunk / (y + 1e-12), 0.0, 1.0)
    V_r = V[:, :r_gd]
    proj = V_r * (shrink / rms_scale)[None, :]
    X_den = _project_linear_streaming(X, mean, proj, device=device)
    return {
        "X_den": X_den, "mean": mean, "rms_scale": rms_scale, "V_r": V_r, "shrink": shrink,
        "s": s, "r_gd": r_gd, "r_mp": r_gd, "r_subspace": r_gd,
        "sigma_mp2": sigma_mp2, "tau_gd": float(tau_gd),
    }


def _project_linear_streaming(X: np.ndarray, mean: np.ndarray, proj: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Streaming (X - mean) @ proj on CPU or CUDA with float64 centering before float32 cast."""
    N = X.shape[0]
    r = proj.shape[1]
    out_dtype = np.float32 if N > 50000 else np.float64
    out = np.empty((N, r), dtype=out_dtype)
    if device == "cuda" and _HAS_TORCH and N >= 16384:
        t_dtype = torch.float32 if N > 50000 else torch.float64
        proj_t = torch.as_tensor(proj, dtype=t_dtype, device="cuda")
        chunk = 131072 if N > 50000 else 65536
        with torch.no_grad():
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                xb_c = (np.asarray(X[s0:s1], dtype=np.float64) - mean).astype(out_dtype, copy=False)
                yb = torch.as_tensor(xb_c, dtype=t_dtype, device="cuda") @ proj_t
                out[s0:s1] = yb.cpu().numpy().astype(out_dtype, copy=False)
        return out
    chunk = 65536
    p_cast = proj.astype(out_dtype)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xb_c = (np.asarray(X[s0:s1], dtype=np.float64) - mean).astype(out_dtype, copy=False)
        out[s0:s1] = xb_c @ p_cast
    return out


def twonn_intrinsic_dim(X: np.ndarray, max_pts: int = 16384, seed: int = 0) -> float:
    """TWO-NN Pareto MLE intrinsic dimension estimator (Facco et al., 2017)."""
    from sklearn.neighbors import NearestNeighbors

    N, D = X.shape
    if N < 4:
        return float(max(1, D))
    if N > max_pts:
        rng = np.random.default_rng(seed)
        Xs = X[rng.choice(N, size=max_pts, replace=False)]
    else:
        Xs = X
    nn = NearestNeighbors(n_neighbors=3, algorithm="auto", n_jobs=-1)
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


def _berry_harlim_pilot(X_sub: np.ndarray) -> tuple[float, float]:
    """Berry-Harlim (2016) global scaling-dimension extremum on a pilot subset."""
    D2 = cdist(X_sub, X_sub, metric="sqeuclidean")
    off = D2[D2 > 1e-12]
    if len(off) == 0:
        return 1.0, 1.0
    lo = max(float(np.percentile(off, 0.5)) / 4.0, 1e-10)
    hi = max(float(np.median(off)) * 2.0, lo * 10.0)
    grid = np.geomspace(lo, hi, 48)
    log_e = np.log(grid)
    log_s = np.array([np.log(np.mean(np.exp(-D2 / (4.0 * e))) + 1e-30) for e in grid])
    d_curve = 2.0 * np.gradient(log_s, log_e)
    idx = int(np.argmax(d_curve))
    return float(grid[idx]), max(float(d_curve[idx]), 0.5)


def select_rpcholesky_landmarks(
    X_den: np.ndarray,
    sigma_mp2: float,
    seed: int = 0,
    max_landmarks_cap: int = 1200,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """
    Self-stopping block-batched RPCholesky landmark covering in O(N * M) time.
    Stops continuously once Nystrom trace residual converges or marginal effective
    degrees of freedom per added landmark drops below 1 / sqrt(d_eff) at the
    Marchenko-Pastur noise ridge.
    """
    N, d_emb = X_den.shape
    rng = np.random.default_rng(seed)
    n_pil = min(N, 512)
    pil_idx = rng.choice(N, size=n_pil, replace=False)
    eps_pilot, d_pil = _berry_harlim_pilot(X_den[pil_idx].astype(np.float64))
    eps_pilot = max(eps_pilot, 0.5 * sigma_mp2 * max(1.0, d_pil), 1e-8)

    if N <= 256:
        return np.arange(N, dtype=int), eps_pilot

    cap = min(N, max_landmarks_cap)
    inv_4eps = 1.0 / (4.0 * eps_pilot)
    # Exact kernel noise floor induced by Marchenko-Pastur variance sigma_mp2
    noise_k_floor = float(1.0 - np.exp(-sigma_mp2 / (4.0 * eps_pilot)))

    def _should_stop(m_cur: int, mean_res: float, chosen_cur: np.ndarray, prev_deff: float, prev_m: int) -> tuple[bool, float]:
        if mean_res <= 1e-3:
            return True, prev_deff
        Z_cur = X_den[chosen_cur].astype(np.float64)
        D2_cur = cdist(Z_cur, Z_cur, metric="sqeuclidean")
        evals = np.maximum(np.linalg.eigvalsh(np.exp(-D2_cur * inv_4eps)), 0.0)
        # Single continuous Nystrom effective-dimension stopping law:
        # stop once mean trace residual meets the Marchenko-Pastur kernel noise floor
        # AND marginal effective degrees of freedom gain drops below 1/sqrt(d_eff).
        lam_reg = max(1e-3, noise_k_floor * float(m_cur) * 0.05)
        deff = float(np.sum(evals / (evals + lam_reg)))
        delta_deff = deff - prev_deff
        dm = max(1, m_cur - prev_m)
        if prev_m > 0 and mean_res <= max(noise_k_floor, 1e-2) and (delta_deff / dm < 1.0 / np.sqrt(max(deff, 1.0))):
            return True, deff
        return False, deff

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if N > 50000 else torch.float64
            X_t = torch.as_tensor(X_den, dtype=t_dtype, device="cuda")
            x_norm2 = (X_t * X_t).sum(dim=1)
            diag_res = torch.ones(N, dtype=t_dtype, device="cuda")
            F = torch.empty((N, cap), dtype=t_dtype, device="cuda")
            chosen = np.empty(cap, dtype=int)
            m = 0
            block = 16
            next_check = 64
            prev_deff = 0.0
            prev_m = 0
            while m < cap:
                probs = torch.clamp(diag_res, min=0.0).to(torch.float64)
                s_p = float(probs.sum().item())
                if s_p <= 1e-12:
                    break
                n_pos = int((probs > 0.0).sum().item())
                if n_pos <= 0:
                    break
                b_now = min(block, cap - m, n_pos)
                # Identical stratified inverse-CDF sampling using the exact same NumPy PCG64 rng as CPU!
                cdf = torch.cumsum(probs, dim=0)
                cdf = cdf / cdf[-1]
                u_np = (np.arange(b_now, dtype=np.float64) + rng.random(b_now)) / b_now
                u_t = torch.as_tensor(u_np, dtype=torch.float64, device="cuda")
                cand = torch.clamp(torch.searchsorted(cdf, u_t, right=True), 0, N - 1)
                p_arr = np.unique(cand.cpu().numpy())
                if len(p_arr) == 0:
                    break
                piv_t = torch.as_tensor(p_arr, dtype=torch.long, device="cuda")
                P_pts = X_t[piv_t]
                p_norm2 = x_norm2[piv_t]
                D2_blk = torch.clamp(x_norm2[:, None] + p_norm2[None, :] - 2.0 * (X_t @ P_pts.T), min=0.0)
                G_blk = torch.exp(-D2_blk * float(inv_4eps))
                if m > 0:
                    G_blk = G_blk - F[:, :m] @ F[piv_t, :m].T
                m0 = m
                for j in range(len(p_arr)):
                    idx_j = int(p_arr[j])
                    col = G_blk[:, j]
                    if m > m0:
                        col = col - F[:, m0:m] @ F[idx_j, m0:m]
                    piv = float(col[idx_j].item())
                    if piv <= 1e-8:
                        diag_res[idx_j] = 0.0
                        continue
                    f_col = col / float(np.sqrt(piv))
                    F[:, m] = f_col
                    diag_res = torch.clamp(diag_res - f_col * f_col, min=0.0)
                    diag_res[idx_j] = 0.0
                    chosen[m] = idx_j
                    m += 1
                    if m >= cap:
                        break
                if m >= next_check:
                    mean_res = float(diag_res.mean().item())
                    stop, prev_deff = _should_stop(m, mean_res, chosen[:m], prev_deff, prev_m)
                    prev_m = m
                    if stop:
                        break
                    next_check = min(cap, int(next_check * 1.5))
            del X_t, x_norm2, diag_res, F
            torch.cuda.empty_cache()
        return np.sort(chosen[:m]), eps_pilot

    # Vectorized CPU block RPCholesky (unified block-16 pivoting for every N > 256)
    X_w = np.ascontiguousarray(X_den, dtype=np.float32 if N > 50000 else np.float64)
    x_norm2 = np.sum(X_w * X_w, axis=1)
    diag_res = np.ones(N, dtype=X_w.dtype)
    F = np.empty((N, cap), dtype=X_w.dtype)
    chosen = np.empty(cap, dtype=int)
    m = 0
    block = 16
    next_check = 64
    prev_deff = 0.0
    prev_m = 0
    while m < cap:
        probs = np.maximum(diag_res, 0.0).astype(np.float64, copy=False)
        s_p = float(probs.sum())
        if s_p <= 1e-12:
            break
        n_pos = int(np.count_nonzero(probs > 0.0))
        if n_pos <= 0:
            break
        b_now = min(block, cap - m, n_pos)
        cdf = np.cumsum(probs)
        cdf /= cdf[-1]
        u = (np.arange(b_now, dtype=np.float64) + rng.random(b_now)) / b_now
        cand = np.searchsorted(cdf, u, side="right")
        cand = np.clip(cand, 0, N - 1)
        p_arr = np.unique(cand)
        if len(p_arr) == 0:
            break
        P_pts = X_w[p_arr]
        p_norm2 = x_norm2[p_arr]
        D2_blk = np.maximum(x_norm2[:, None] + p_norm2[None, :] - 2.0 * (X_w @ P_pts.T), 0.0)
        G_blk = np.exp(-D2_blk * inv_4eps)
        if m > 0:
            G_blk = G_blk - F[:, :m] @ F[p_arr, :m].T
        m0 = m
        for j in range(len(p_arr)):
            idx_j = int(p_arr[j])
            col = G_blk[:, j]
            if m > m0:
                col = col - F[:, m0:m] @ F[idx_j, m0:m]
            piv = float(col[idx_j])
            if piv <= 1e-8:
                diag_res[idx_j] = 0.0
                continue
            f_col = col / np.sqrt(piv)
            F[:, m] = f_col
            diag_res = np.maximum(diag_res - f_col * f_col, 0.0)
            diag_res[idx_j] = 0.0
            chosen[m] = idx_j
            m += 1
            if m >= cap:
                break
        if m >= next_check:
            mean_res = float(diag_res.mean())
            stop, prev_deff = _should_stop(m, mean_res, chosen[:m], prev_deff, prev_m)
            prev_m = m
            if stop:
                break
            next_check = min(cap, int(next_check * 1.5))

    return np.sort(chosen[:m]), eps_pilot


def local_berry_harlim_bandwidths(
    Z: np.ndarray,
    mass: np.ndarray,
    eps_fallback: float,
    sigma_mp2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-landmark Berry-Harlim (2016) local tangent bandwidths via unimodal scaling-dimension
    extremum argmax_eps 2 * d(log S_a)/d(log eps) inside the local mesoscopic window
    [lo_global, 16 * eps_pilot], followed by 1-hop log-harmonic smoothing.
    """
    M = Z.shape[0]
    D2 = cdist(Z, Z, metric="sqeuclidean")
    if M <= 2:
        return np.full(M, max(eps_fallback, 1e-6)), np.ones(M), D2

    D2_pos = np.where(D2 > 1e-12, D2, np.inf)
    min_d2 = np.min(D2_pos, axis=1)
    lo_global = max(1e-10, float(sigma_mp2), float(np.percentile(min_d2, 1.0)) * 0.25)
    hi_global = max(lo_global * 10.0, float(eps_fallback) * 16.0)
    eps_grid = np.geomspace(lo_global, hi_global, 48)
    log_e = np.log(eps_grid)

    w = mass / (mass.sum() + 1e-30)
    S_mat = np.zeros((M, len(eps_grid)), dtype=np.float64)
    for gi, eps in enumerate(eps_grid):
        K = np.exp(-D2 / (4.0 * eps))
        S_mat[:, gi] = K @ w

    log_S = np.log(np.maximum(S_mat, 1e-300))
    d_mat = 2.0 * np.gradient(log_S, log_e, axis=1)

    best_idx = np.argmax(d_mat, axis=1)
    best_eps = eps_grid[best_idx]
    best_d = d_mat[np.arange(M), best_idx]

    still_bad = best_d <= 0.1
    if np.any(still_bad):
        D2_s = np.sort(D2, axis=1)
        k_fb = min(4, M - 1)
        best_eps[still_bad] = np.maximum(D2_s[still_bad, k_fb] / 4.0, 1e-8)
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
    """
    N = X_den.shape[0]
    M = Z.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)

    mass = np.zeros(M, dtype=np.float64)
    z_cell = np.empty(N, dtype=np.float64)
    argmax_lm = np.empty(N, dtype=np.int32)

    uniq_t = None
    t_mass = None
    if time_labels is not None:
        tl = np.asarray(time_labels, dtype=np.float64)
        uniq_t = np.sort(np.unique(tl[np.isfinite(tl)]))
        t_mass = np.zeros((len(uniq_t), M), dtype=np.float64)

    pot_num = np.zeros(M, dtype=np.float64) if potency is not None else None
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
            tl_all = np.asarray(time_labels, dtype=np.float64) if time_labels is not None else None

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                amax = torch.argmax(A, dim=1)
                argmax_lm[s0:s1] = amax.cpu().numpy().astype(np.int32)
                K = torch.exp(A)
                zs = K.sum(dim=1)
                z_cell[s0:s1] = zs.cpu().numpy().astype(np.float64)
                A_shift = A - A.max(dim=1, keepdim=True).values
                W = torch.exp(A_shift)
                W = W / (W.sum(dim=1, keepdim=True) + 1e-30)
                mass_t += W.sum(dim=0, dtype=torch.float64)
                if pot_num_t is not None and pot_t_all is not None:
                    pot_num_t += (W.T @ pot_t_all[s0:s1]).to(torch.float64)
                if vel_num_t is not None and velocity_den is not None:
                    Vb = torch.as_tensor(velocity_den[s0:s1], dtype=t_dtype, device="cuda")
                    vel_num_t += (W.T @ Vb).to(torch.float64)
                if t_mass_t is not None and tl_all is not None:
                    tb = tl_all[s0:s1]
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
        tl_all = np.asarray(time_labels, dtype=np.float64) if time_labels is not None else None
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
            mass += W.sum(axis=0)
            if pot_num is not None and potency is not None:
                pot_num += W.T @ np.asarray(potency[s0:s1], dtype=np.float64)
            if vel_num is not None and velocity_den is not None:
                vel_num += W.T @ np.asarray(velocity_den[s0:s1], dtype=np.float64)
            if t_mass is not None and tl_all is not None:
                tb = tl_all[s0:s1]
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
    if vel_num is not None:
        out["velocity_lm"] = vel_num / mass_safe[:, None]
    if t_mass is not None and uniq_t is not None:
        rhos = t_mass / np.maximum(t_mass.sum(axis=1, keepdims=True), 1e-12)
        out["rhos"] = rhos
        out["uniq_t"] = uniq_t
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
) -> dict:
    """Streaming O(N * M) Nystrom partition-of-unity lifting (CPU or CUDA)."""
    N = X_den.shape[0]
    inv_4eps = (1.0 / (4.0 * np.maximum(eps_a, 1e-12))).astype(np.float64)
    out = {}
    for k in fields_1d:
        out[k] = np.full(N, np.nan, dtype=np.float64)
    for k, arr in fields_2d.items():
        out[k] = np.zeros((N, arr.shape[1]), dtype=np.float64)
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

    if device == "cuda" and _HAS_TORCH:
        with torch.no_grad():
            t_dtype = torch.float32 if N > 50000 else torch.float64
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

            bs = max(batch_size, 32768) if N > 50000 else batch_size
            for s0 in range(0, N, bs):
                s1 = min(N, s0 + bs)
                Xb = torch.as_tensor(X_den[s0:s1], dtype=t_dtype, device="cuda")
                xb_n2 = (Xb * Xb).sum(dim=1)
                D2 = torch.clamp(xb_n2[:, None] + z_norm2[None, :] - 2.0 * (Xb @ Z_t.T), min=0.0)
                A = -D2 * inv_t[None, :]
                argmax_lm[s0:s1] = torch.argmax(A, dim=1).cpu().numpy().astype(np.int32)
                K = torch.exp(A)
                z_cell[s0:s1] = K.sum(dim=1).cpu().numpy().astype(np.float64)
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
                    out[k][s0:s1] = (W @ f2_t[k]).cpu().numpy().astype(np.float64)
                if theta_lm is not None:
                    wft = (W @ fth_t).cpu().numpy()
                    s_v = (W @ sth_t).cpu().numpy()
                    c_v = (W @ cth_t).cpu().numpy()
                    ang = np.arctan2(s_v, c_v) % (2.0 * np.pi)
                    ang[wft < 0.5] = np.nan
                    out["cyclic_phase"][s0:s1] = ang
            del Z_t, z_norm2, inv_t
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
                out[k][s0:s1] = W @ arr
            if theta_lm is not None:
                wf = W @ fin_th.astype(np.float64)
                ang = np.arctan2(W @ sin_th, W @ cos_th) % (2.0 * np.pi)
                ang[wf < 0.5] = np.nan
                out["cyclic_phase"][s0:s1] = ang

    out["z_cell"] = z_cell
    out["argmax_lm"] = argmax_lm
    return out


def build_mesoscopic_substrate(
    X: np.ndarray,
    time_labels: np.ndarray | None = None,
    potency_prior: np.ndarray | None = None,
    velocity_prior: np.ndarray | None = None,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """
    Build the complete streaming mesoscopic geometric substrate on X in R^{N x D}.
    """
    dev = resolve_device(device)
    X_arr = np.asarray(X)
    N, D = X_arr.shape
    gd = gavish_donoho_denoise(X_arr, seed=seed, device=dev)
    X_den = gd["X_den"]

    vel_den = None
    if velocity_prior is not None:
        V_arr = np.asarray(velocity_prior, dtype=np.float64)
        rms = max(float(gd["rms_scale"]), 1e-12)
        if gd["r_gd"] > 0:
            proj = gd["V_r"] * (gd["shrink"] / rms)[None, :]
        else:
            proj = np.eye(D) / rms
        vel_den = _project_linear_streaming(V_arr, np.zeros((1, D), dtype=np.float64), proj, device=dev)

    has_time_global = False
    if time_labels is not None:
        tl = np.asarray(time_labels, dtype=np.float64)
        uniq = np.unique(tl[np.isfinite(tl)])
        has_time_global = len(uniq) >= 2

    if gd["r_gd"] == 0:
        rng = np.random.default_rng(seed)
        M0 = min(N, 256)
        lm_idx = np.sort(rng.choice(N, size=M0, replace=False))
        Z = X_den[lm_idx].astype(np.float64)
        D2 = cdist(Z, Z, metric="sqeuclidean")
        off = D2[D2 > 1e-12]
        eps0 = max(float(np.median(off)) / 4.0 if len(off) > 0 else 1.0, 1e-6)
        eps_a = np.full(M0, eps0, dtype=np.float64)
        st = nystrom_stream_stats(X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev)
        return {
            "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M0, "device": dev,
            "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": np.full(M0, float(D)),
            "mass": st["mass"], "z_cell": st["z_cell"], "z_sorted": st["z_sorted"], "argmax_lm": st["argmax_lm"],
            "potency_lm": st.get("potency_lm"), "velocity_lm": st.get("velocity_lm"),
            "rhos": st.get("rhos"), "uniq_t": st.get("uniq_t"),
            "comp_lm": np.zeros(M0, dtype=int), "comp_cell": np.zeros(N, dtype=int),
            "n_components": 1,
            "components": [{
                "cid": 0, "lm_idx": np.arange(M0), "cell_idx": np.arange(N),
                "M_c": M0, "N_c": N, "Z_c": Z, "D2_c": D2, "eps_c": eps_a, "eps_bar": eps0,
                "mass_c": st["mass"], "d_c": float(D), "K_c": np.exp(-D2 / (4.0 * eps0)),
                "op_one": None, "mu1": 1.0, "force_mp_static": True,
            }],
        }

    lm_idx, eps_pilot = select_rpcholesky_landmarks(X_den, gd["sigma_mp2"], seed=seed, device=dev)
    Z = X_den[lm_idx].astype(np.float64)
    M = len(lm_idx)

    # First pass at pilot bandwidth for landmark masses
    st_pil = nystrom_stream_stats(X_den, Z, np.full(M, eps_pilot), device=dev)
    eps_a, d_loc_a, D2 = local_berry_harlim_bandwidths(Z, st_pil["mass"], eps_pilot, sigma_mp2=gd["sigma_mp2"])

    # Second pass at exact local Berry-Harlim bandwidths
    st = nystrom_stream_stats(
        X_den, Z, eps_a, time_labels=time_labels, potency=potency_prior, velocity_den=vel_den, device=dev,
    )
    mass = st["mass"]
    argmax_lm = st["argmax_lm"]

    # Local tangent ball: chi^2_d mean + 1 std concentration ball
    r2_a = 2.0 * (d_loc_a + np.sqrt(2.0 * d_loc_a)) * eps_a
    r2_mat = np.sqrt(np.outer(r2_a, r2_a))
    eps_geom = np.sqrt(np.outer(eps_a, eps_a))
    K_sym = np.exp(-D2 / (4.0 * eps_geom))
    adj_local = (D2 <= r2_mat) & (~np.eye(M, dtype=bool))
    n_comp_raw, comp_lm = connected_components(sp.csr_matrix(adj_local.astype(int)), directed=False)

    # Genuine connected components (zero artificial force-merging of disconnected populations!)
    _, comp_lm = np.unique(comp_lm, return_inverse=True)
    n_comp = int(comp_lm.max()) + 1
    comp_cell = comp_lm[argmax_lm]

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

        # Lazy Coifman-Lafon alpha = 1 Laplace-Beltrami operator
        K_use = np.where(D2c <= 2.0 * r2_c, Kc, 0.0)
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
            evals = np.ones(Mc)
            psi = np.ones((Mc, Mc))
            mu = np.zeros(Mc)
        else:
            sp_i = np.sqrt(pi)
            S = (sp_i[:, None] * P) / (sp_i[None, :] + 1e-30)
            S = 0.5 * (S + S.T)
            # Compute enough eigenpairs so the heat-kernel tail exp(-mu_k / mu_2) < 1e-4 (exact parity across Mc!)
            k_spec = min(Mc - 2, max(32, int(np.ceil(2.5 * np.sqrt(Mc)))))
            if Mc > 400 and k_spec < Mc // 2:
                try:
                    S_sp = sp.csr_matrix(S)
                    v0_geo = np.ones(Mc, dtype=np.float64) / np.sqrt(float(Mc))
                    evals, evecs = eigsh(S_sp, k=k_spec, which="LA", v0=v0_geo, maxiter=2000)
                except Exception:
                    evals, evecs = eigh(S)
            else:
                evals, evecs = eigh(S)
            order = np.argsort(evals)[::-1]
            evals = np.clip(evals[order], -1.0, 1.0)
            evecs = evecs[:, order]
            psi = evecs / (sp_i[:, None] + 1e-30)
            mu = np.maximum(1.0 - evals, 0.0) / max(eps_bar_c, 1e-12)
        op_one = {"P": P, "pi": pi, "evals": evals, "psi": psi, "mu": mu}
        d_c = twonn_intrinsic_dim(X_den[cell_c], seed=seed + cid) if len(cell_c) >= 16 else float(np.median(d_loc_a[lm_c]))
        mu1 = float(op_one["mu"][1]) if Mc >= 2 and op_one["mu"][1] > 1e-12 else 1.0
        components.append({
            "cid": cid, "lm_idx": lm_c, "cell_idx": cell_c,
            "M_c": Mc, "N_c": len(cell_c), "Z_c": Zc, "D2_c": D2c,
            "eps_c": eps_c, "eps_bar": eps_bar_c, "mass_c": mc, "d_c": d_c,
            "K_c": Kc, "adj_local_c": adj_c, "op_one": op_one,
            "mu1": mu1, "force_mp_static": False,
        })

    return {
        "gd": gd, "X_den": X_den, "vel_den": vel_den, "N": N, "D": D, "M": M, "device": dev,
        "lm_idx": lm_idx, "Z": Z, "D2": D2, "eps_a": eps_a, "d_loc_a": d_loc_a,
        "mass": mass, "z_cell": st["z_cell"], "z_sorted": st["z_sorted"], "argmax_lm": argmax_lm,
        "potency_lm": st.get("potency_lm"), "velocity_lm": st.get("velocity_lm"),
        "rhos": st.get("rhos"), "uniq_t": st.get("uniq_t"),
        "comp_lm": comp_lm, "comp_cell": comp_cell, "n_components": len(components),
        "components": components,
    }


def test_component_static_null(
    X_orig_c: np.ndarray,
    comp: dict,
    has_significant_h1: bool = False,
    has_significant_flux: bool = False,
    seed: int = 0,
) -> dict:
    """
    Single unified unimodal Gaussian-null abstention test (exact chi^2_{2r+1} Schwarz BIC).

    Tests the Gavish-Donoho signal subspace Y in R^{N_c x r} (whitened to zero mean,
    identity covariance) against the exact Gaussian null Y ~ N(0, I_r):
      - Marginal Jarque-Bera normality statistic T_JB = (N_c / 6) * sum_j (S_j^2 + K_j^2 / 4)  ~ chi^2_{2r}
      - Radial chi^2_r variance statistic        T_R  = (N_c / (8 r^2 + 48 r)) * (Var(||y||^2) - 2r)^2 ~ chi^2_1
      - Exact Schwarz BIC: delta_BIC = (T_JB + T_R) - (2r + 1) * ln(N_c)

    Single unified abstention law across both spike and isotropic-bulk paths:
    abstains cleanly (is_static = True) iff the component is degenerate or delta_BIC <= 0.
    """
    if has_significant_h1 or has_significant_flux:
        return {"is_static": False, "reason": "h1_or_flux", "delta_bic": 100.0}
    if comp.get("force_mp_static", False):
        return {"is_static": True, "reason": "mp_isotropic_noise", "delta_bic": -10.0}

    N_c = X_orig_c.shape[0]
    if N_c < 4 or comp["M_c"] < 3:
        return {"is_static": True, "reason": "degenerate_size", "delta_bic": -10.0}

    if N_c > 16384:
        rng = np.random.default_rng(seed)
        X_sub = np.asarray(X_orig_c[rng.choice(N_c, size=16384, replace=False)], dtype=np.float64)
    else:
        X_sub = np.asarray(X_orig_c, dtype=np.float64)

    gd_c = gavish_donoho_denoise(X_sub, seed=seed, device="cpu")
    r_gd = gd_c.get("r_subspace", gd_c["r_gd"])
    if r_gd == 0 or gd_c["rms_scale"] <= 0.0:
        return {"is_static": True, "reason": "mp_isotropic_noise", "delta_bic": -10.0}

    Xc = X_sub - gd_c["mean"]
    U_sig = Xc @ gd_c["V_r"]
    std_sig = np.std(U_sig, axis=0)
    keep = std_sig > 1e-10 * (float(np.max(std_sig)) + 1e-12)
    if not np.any(keep):
        return {"is_static": True, "reason": "constant", "delta_bic": -10.0}
    Y_sig = U_sig[:, keep] / std_sig[keep]
    r_eff = Y_sig.shape[1]
    n_obs = float(len(Y_sig))

    # Exact chi^2_{2r} Jarque-Bera + chi^2_1 Mahalanobis radial variance statistic
    skew = np.mean(Y_sig ** 3, axis=0)
    ex_kurt = np.mean(Y_sig ** 4, axis=0) - 3.0
    t_jb = float(np.sum((n_obs / 6.0) * (skew ** 2 + 0.25 * (ex_kurt ** 2))))

    r2 = np.sum(Y_sig ** 2, axis=1)
    t_rad = float((n_obs / (8.0 * float(r_eff) ** 2 + 48.0 * float(r_eff))) * ((float(np.var(r2)) - 2.0 * float(r_eff)) ** 2))

    # Exact Schwarz BIC with (2*r_eff + 1) degrees of freedom
    delta_bic = (t_jb + t_rad) - float(2 * r_eff + 1) * float(np.log(max(n_obs, 2.0)))

    if delta_bic <= 0.0:
        return {
            "is_static": True, "reason": "gaussian_null_bic",
            "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
        }
    return {
        "is_static": False, "reason": "structured_manifold",
        "r_gd": r_gd, "delta_bic": round(float(delta_bic), 2),
    }


nystrom_stream_lift = nystrom_lift_streaming
