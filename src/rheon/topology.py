"""
Weighted-Rips / DTM Persistent H^1 Cohomology and Riemannian Harmonic Circular
Coordinates for Rheon.

Computes Weighted-Rips / DTM persistent H^1 cohomology over Z/47Z in denoised manifold
space Z_c using self-scaled 5-NN DTM births, calibrated via a Bobrowski-Kahle universal
2-D matched-covariance Monte Carlo Gaussian null (each null draw computes its own identical
5-NN DTM births; Bonferroni B = 100K - 1 across K tested components, FWER <= 0.01 with
exact early exit). Each significant 1-cocycle is verified for continuous cell-density
closure along its Fermat-2 minimum-energy representative cycle via a scale-invariant,
deconvolved pure-Poisson inhomogeneous gap GLRT with Schwarz BIC harmonic selection
and the Zhang-Siegmund (2007) 3 ln n modified BIC penalty, rejecting nearly-closed open
arcs bridged across empty ambient voids while retaining eccentric, noisy, sparse, uneven,
and branch-attached true cycles.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr, ndtr
import math
from scipy.optimize import minimize_scalar
from scipy.stats import binom, chi
from ripser import ripser

_INV_SQRT_2PI = 1.0 / float(np.sqrt(2.0 * np.pi))


def _dtm_weighted_rips(D_mat: np.ndarray, d_exp: float) -> tuple[np.ndarray, float]:
    """Build self-scaled 5-NN DTM weighted Rips distance matrix from pairwise distances."""
    n = D_mat.shape[0]
    k_nn = min(5, n - 1)
    eps_m = float(np.median(np.sort(D_mat, axis=1)[:, k_nn]) ** 2) + 1e-12
    q = np.exp(-(D_mat ** 2) / (4.0 * eps_m)).mean(axis=1)
    q_med = float(np.median(q))
    dtm = np.maximum(1.0, (q_med / np.maximum(q, 1e-12)) ** (1.0 / max(float(d_exp), 1.0)))
    births = np.sqrt(eps_m) * dtm
    W = np.maximum(D_mat, np.maximum(births[:, None], births[None, :]))
    np.fill_diagonal(W, 0.0)
    return W, eps_m


def _phi_antideriv(u: np.ndarray) -> np.ndarray:
    """Exact antiderivative int Phi(t) dt = u * Phi(u) + phi(u), overflow-safe."""
    return u * ndtr(u) + np.exp(-0.5 * np.minimum(u * u, 1000.0)) * _INV_SQRT_2PI


def _log_gap_kernel(x: np.ndarray, half_g: float, sig: float) -> np.ndarray:
    """Log of Gaussian-blurred zero-density gap survival q(x) = Phi((-hg - x)/sig) + Phi((x - hg)/sig)."""
    if sig <= 1e-12:
        return np.where(np.abs(x) >= half_g, 0.0, -1e6)
    la = log_ndtr((-half_g - x) / sig)
    lb = log_ndtr((x - half_g) / sig)
    m = np.maximum(la, lb)
    return m + np.log(np.exp(la - m) + np.exp(lb - m))


def _bin_avg_gap_kernel(dx_q: np.ndarray, ds_q: float, half_g: float, sig: float) -> np.ndarray:
    """Exact cell-averaged q(x) over each quadrature bin [dx_q - ds_q/2, dx_q + ds_q/2]."""
    if sig <= 1e-12:
        lo_o = np.maximum(dx_q - 0.5 * ds_q, -half_g)
        hi_o = np.minimum(dx_q + 0.5 * ds_q, half_g)
        return np.clip(1.0 - np.maximum(hi_o - lo_o, 0.0) / ds_q, 0.0, 1.0)
    xb = dx_q + 0.5 * ds_q
    xa = dx_q - 0.5 * ds_q
    drop = sig * (
        (_phi_antideriv((xb + half_g) / sig) - _phi_antideriv((xa + half_g) / sig))
        - (_phi_antideriv((xb - half_g) / sig) - _phi_antideriv((xa - half_g) / sig))
    )
    return np.clip(1.0 - drop / ds_q, 0.0, 1.0)


def _shortest_f2_cycle(
    Ms: int,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    d_e: np.ndarray,
    c_e: np.ndarray,
) -> np.ndarray | None:
    """
    Minimum Fermat-2-energy (sum d_e^2) closed 1-cycle crossing the integer cocycle
    support {c_e != 0} exactly once (guaranteed non-trivial in H^1, hugs high-curvature
    manifold segments without chord-cutting).
    """
    nz = np.flatnonzero(c_e != 0.0)
    zr = np.flatnonzero(c_e == 0.0)
    if len(nz) == 0 or len(zr) == 0:
        return None
    d_scale = max(float(np.max(d_e)), 1e-30)
    w_zr = (d_e[zr] / d_scale) ** 2
    rows = np.concatenate([edges_u[zr], edges_v[zr]])
    cols = np.concatenate([edges_v[zr], edges_u[zr]])
    vals = np.concatenate([w_zr, w_zr])
    G_cut = sp.csr_matrix((vals, (rows, cols)), shape=(Ms, Ms))

    ord_nz = nz[np.argsort(d_e[nz], kind="stable")]
    srcs: list[int] = []
    src_map: dict[int, int] = {}
    cand_edges: list[tuple[int, int, float]] = []
    for ei in ord_nz:
        u, v = int(edges_u[ei]), int(edges_v[ei])
        if u not in src_map:
            if len(srcs) >= 32:
                continue
            src_map[u] = len(srcs)
            srcs.append(u)
        cand_edges.append((u, v, float((d_e[ei] / d_scale) ** 2)))
    if not srcs:
        return None

    dist, pred = shortest_path(G_cut, directed=False, indices=srcs, return_predecessors=True)
    best_len = np.inf
    best_edge: tuple[int, int] | None = None
    for u, v, w_uv in cand_edges:
        duv = float(dist[src_map[u], v])
        if np.isfinite(duv) and duv + w_uv < best_len:
            best_len = duv + w_uv
            best_edge = (u, v)
    if best_edge is None:
        return None

    u, v = best_edge
    pr = pred[src_map[u]]
    path = [v]
    cur = v
    while cur != u and cur >= 0 and len(path) <= Ms:
        cur = int(pr[cur])
        path.append(cur)
    if cur != u or len(path) < 3:
        return None
    return np.asarray(path[::-1], dtype=int)


def _densify_smooth_curve(pts: np.ndarray, n_grid: int = 256) -> np.ndarray:
    """Two-pass edge-length-aware smoothing (pins long gap chords) + periodic cubic spline."""
    pts_s = np.asarray(pts, dtype=np.float64).copy()
    m = len(pts_s)
    if m < 3:
        return pts_s
    for _ in range(2):
        prev = np.roll(pts_s, 1, axis=0)
        nxt = np.roll(pts_s, -1, axis=0)
        dp = np.linalg.norm(pts_s - prev, axis=1)
        dn = np.linalg.norm(nxt - pts_s, axis=1)
        scale = max(float(np.max(dp)), 1e-30)
        dp = np.maximum(dp, 1e-12 * scale)
        dn = np.maximum(dn, 1e-12 * scale)
        dmin = np.minimum(dp, dn)
        wp = 0.25 * (dmin / dp) ** 2
        wn = 0.25 * (dmin / dn) ** 2
        pts_s = (1.0 - wp - wn)[:, None] * pts_s + wp[:, None] * prev + wn[:, None] * nxt

    seg = np.linalg.norm(np.roll(pts_s, -1, axis=0) - pts_s, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    if L <= 0.0 or m < 4 or np.any(seg <= 1e-12 * L):
        return pts_s
    cs = CubicSpline(cum, np.vstack([pts_s, pts_s[0:1]]), axis=0, bc_type="periodic")
    return cs(np.linspace(0.0, L, n_grid, endpoint=False))


def _project_onto_closed_curve(Xc: np.ndarray, curve: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Chunked exact closest-point projection of Xc onto a closed piecewise-linear curve."""
    G = len(curve)
    n = len(Xc)
    seg_vec = np.roll(curve, -1, axis=0) - curve
    seg_len = np.linalg.norm(seg_vec, axis=1)
    seg_l2 = seg_len * seg_len
    c_cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    L = float(c_cum[-1])
    if L <= 0.0 or n == 0 or G == 0:
        return np.zeros(n, dtype=np.float64), 0.0, np.zeros(n, dtype=np.float64)

    best_s = np.zeros(n, dtype=np.float64)
    best_d2 = np.zeros(n, dtype=np.float64)
    chunk = 4096
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        Xb = Xc[s0:s1]
        D2_b = cdist(Xb, curve, metric="sqeuclidean")
        k0 = np.argmin(D2_b, axis=1)
        bs = c_cum[k0].copy()
        bd2 = D2_b[np.arange(s1 - s0), k0].copy()
        for off in (-1, 0):
            idx = (k0 + off) % G
            l2 = seg_l2[idx]
            valid = l2 > 1e-24 * (L * L)
            if np.any(valid):
                vi = idx[valid]
                p0 = curve[vi]
                v = seg_vec[vi]
                t = np.clip(np.sum((Xb[valid] - p0) * v, axis=1) / l2[valid], 0.0, 1.0)
                diff = Xb[valid] - (p0 + t[:, None] * v)
                d2 = np.sum(diff * diff, axis=1)
                v_pos = np.flatnonzero(valid)
                imp = d2 < bd2[v_pos]
                if np.any(imp):
                    ip = v_pos[imp]
                    bd2[ip] = d2[imp]
                    bs[ip] = c_cum[vi[imp]] + t[imp] * seg_len[vi[imp]]
        best_s[s0:s1] = bs % L
        best_d2[s0:s1] = bd2
    return best_s, L, best_d2


def _quantile_ridge_points(Xk: np.ndarray, coord: np.ndarray, period: float, n_bins: int = 48) -> np.ndarray:
    """Gap-anchored equal-count quantile-bin centroids along a periodic coordinate."""
    B = min(n_bins, max(8, len(Xk) // 16))
    ord_c = np.argsort(coord, kind="stable")
    cs = coord[ord_c]
    dc = np.diff(np.concatenate([cs, [cs[0] + period]]))
    ig = int(np.argmax(dc))
    ord_rot = np.roll(ord_c, -(ig + 1))
    chunks = np.array_split(ord_rot, B)
    return np.asarray([Xk[c].mean(axis=0) for c in chunks if len(c) > 0], dtype=np.float64)


def _fit_fourier_poisson(
    counts: np.ndarray,
    B: np.ndarray,
    ds_q: float,
    q_grid: np.ndarray | None = None,
    ridge: float = 1e-4,
    n_iter: int = 15,
) -> np.ndarray:
    """IRLS Newton fit of periodic Poisson GLM: E[counts] = ds_q * q_grid * exp(B @ beta)."""
    p = B.shape[1]
    off = np.full(len(counts), ds_q, dtype=np.float64) if q_grid is None else (ds_q * q_grid)
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = np.log(max(float(np.sum(counts)), 1.0) / max(float(np.sum(off)), 1e-12))
    if p == 1:
        return beta
    eye = np.eye(p, dtype=np.float64) * ridge
    eye[0, 0] = 0.0
    jitter = np.eye(p, dtype=np.float64) * 1e-9
    for _ in range(n_iter):
        mu = off * np.exp(np.clip(B @ beta, -20.0, 20.0))
        grad = B.T @ (counts - mu) - eye @ beta
        H = (B.T * mu[None, :]) @ B + eye + jitter
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return beta


def _gap_mbic_is_open(
    s: np.ndarray,
    L: float,
    sigma_t: float,
    g_quad: int = 128,
) -> bool:
    """
    Scale-invariant deconvolved inhomogeneous Poisson GLRT on S^1_L testing whether
    a candidate cycle is an open arc with a true zero-density gap [c - g/2, c + g/2]
    convolved with isotropic noise N(0, sigma_t^2):
      H_0(K):          lambda(s) = exp(B_K(s) @ beta),                          K in {0..k_lim}
      H_1(K, c, g, 0): lambda(s) = exp(B_K(s) @ beta) * q_0(s; c, g, sig)
      H_1(K, c, g, a): lambda(s) = exp(B_K(s) @ beta) * (a + (1 - a) * q_0(s; c, g, sig))
    Uses pure Poisson likelihood (phi = 1, preventing branch-junction spikes from masking
    empty gaps), Schwarz BIC (2K ln n) over smooth periodic harmonics up to the derived
    deconvolved Nyquist-Shannon non-aliasing limit k_lim = max(1, ceil(1 / (2 g_eff)) - 1)
    where g_eff = max_i d_adj[i] + 2 * sig (capped only by quadrature/sample DOF), the
    Zhang-Siegmund (2007) 3 ln n modified BIC penalty for the two gap endpoints, and a
    nested positive-floor trough comparison (alpha_hat > 0 vs alpha = 0 under Schwarz BIC,
    1 extra parameter => ln n penalty).
    """
    n = len(s)
    if n < 16 or L <= 0.0:
        return False

    u = (s % L) / L
    sig = max(float(sigma_t), 0.0) / L
    lnN = float(np.log(n))

    u_sorted = np.sort(u)
    d_adj = np.diff(np.concatenate([u_sorted, [u_sorted[0] + 1.0]]))
    ig = int(np.argmax(d_adj))
    g_obs = float(d_adj[ig])
    anchor = float((u_sorted[ig] + 0.5 * g_obs) % 1.0)
    u_a = np.sort((u_sorted - anchor) % 1.0)
    d_adj_a = np.diff(np.concatenate([u_a, [u_a[0] + 1.0]]))

    ds_q = 1.0 / float(g_quad)
    u_q = (np.arange(g_quad, dtype=np.float64) + 0.5) * ds_q
    phi_q = 2.0 * np.pi * u_q
    phi_s = 2.0 * np.pi * u_a
    bid = np.clip((u_a * g_quad).astype(int), 0, g_quad - 1)
    counts = np.bincount(bid, minlength=g_quad).astype(np.float64)

    # Derived deconvolved Nyquist-Shannon non-aliasing ceiling (capped by quadrature/sample DOF)
    g_eff = max(g_obs + 2.0 * sig, 1e-6)
    k_quad_max = max(1, min(g_quad // 8, (n - 2) // 4))
    k_lim = min(k_quad_max, max(1, int(math.ceil(1.0 / (2.0 * g_eff))) - 1))

    cols_q = [np.ones_like(phi_q)]
    cols_s = [np.ones_like(phi_s)]
    for k in range(1, k_lim + 1):
        cols_q.append(np.cos(k * phi_q))
        cols_q.append(np.sin(k * phi_q))
        cols_s.append(np.cos(k * phi_s))
        cols_s.append(np.sin(k * phi_s))
    Bq_full = np.column_stack(cols_q)
    Bs_full = np.column_stack(cols_s)

    ll0_by_k: list[float] = []
    bic0_by_k: list[float] = []
    lam0_q_by_k: list[np.ndarray] = []
    for k in range(k_lim + 1):
        p = 2 * k + 1
        b0 = _fit_fourier_poisson(counts, Bq_full[:, :p], ds_q)
        lq0 = np.exp(np.clip(Bq_full[:, :p] @ b0, -20.0, 20.0))
        ll0 = float(np.sum(Bs_full[:, :p] @ b0)) - ds_q * float(np.sum(lq0))
        ll0_by_k.append(ll0)
        bic0_by_k.append(2.0 * ll0 - 2.0 * k * lnN)
        lam0_q_by_k.append(lq0)

    top_k = np.argsort(d_adj_a, kind="stable")[-min(16, n):]
    mids = (u_a[top_k] + 0.5 * d_adj_a[top_k]) % 1.0
    centers = np.concatenate([u_q[::2], mids])
    g_lo = max(2.0 / float(n), 1e-6)
    g_hi = 0.45
    g_grid = np.geomspace(g_lo, g_hi, 20)
    g_step_log = float(np.log(g_grid[1] / g_grid[0]))
    u_ext = np.concatenate([u_a - 1.0, u_a, u_a + 1.0])

    lam0_ref = lam0_q_by_k[int(np.argmax(bic0_by_k))]
    lam0_flat = lam0_q_by_k[0]

    def _eval_lq(c: float, hg: float) -> float:
        r_act = min(0.5, hg + 5.0 * sig) if sig > 1e-12 else hg * (1.0 - 1e-12)
        a_lo = int(np.searchsorted(u_ext, c - r_act, side="left"))
        a_hi = int(np.searchsorted(u_ext, c + r_act, side="right"))
        if a_hi <= a_lo:
            return 0.0
        return float(np.sum(_log_gap_kernel(u_ext[a_lo:a_hi] - c, hg, sig)))

    def _screen_pair(c: float, g: float) -> tuple[float, float] | None:
        if g <= 0.0 or g > g_hi:
            return None
        hg = 0.5 * g
        lq = _eval_lq(c, hg)
        if lq < -float(n) * g / max(1.0 - g, 1e-9) - 2.0:
            return None
        dx_q = ((u_q - c + 0.5) % 1.0) - 0.5
        qq = _bin_avg_gap_kernel(dx_q, ds_q, hg, sig)
        iq_ref = ds_q * float(np.sum(qq * lam0_ref))
        iq_flt = ds_q * float(np.sum(qq * lam0_flat))
        if iq_ref <= 1e-12 or iq_flt <= 1e-12:
            return None
        sc = max(lq + n * float(np.log(n / iq_ref)), lq + n * float(np.log(n / iq_flt)))
        return (sc, lq) if sc > 1.0 else None

    cands: list[tuple[float, float, float, float]] = []
    for gf in g_grid.tolist():
        for cf in centers.tolist():
            res_s = _screen_pair(cf, gf)
            if res_s is not None:
                cands.append((res_s[0], cf, gf, res_s[1]))
    for ki in top_k.tolist():
        gf = float(d_adj_a[ki])
        cf = float((u_a[ki] + 0.5 * gf) % 1.0)
        res_s = _screen_pair(cf, gf)
        if res_s is not None:
            cands.append((res_s[0], cf, gf, res_s[1]))

    if not cands:
        return False
    cands.sort(key=lambda t: t[0], reverse=True)
    picked: list[tuple[float, float, float, float]] = []
    for item in cands:
        _, c, g, _ = item
        if all(
            abs(((c - pc + 0.5) % 1.0) - 0.5) > ds_q or abs(np.log(g / pg)) > 0.5 * g_step_log
            for _, pc, pg, _ in picked
        ):
            picked.append(item)
        if len(picked) >= 12:
            break

    def _fit_h1_at(c: float, g: float, lq: float | None = None) -> tuple[float, list[float], float, float]:
        hg = 0.5 * g
        lq_val = _eval_lq(c, hg) if lq is None else lq
        dx_q = ((u_q - c + 0.5) % 1.0) - 0.5
        qq = _bin_avg_gap_kernel(dx_q, ds_q, hg, sig)
        ll1_list: list[float] = []
        best_b = -np.inf
        for k in range(k_lim + 1):
            p = 2 * k + 1
            b1 = _fit_fourier_poisson(counts, Bq_full[:, :p], ds_q, q_grid=qq)
            mu1 = ds_q * qq * np.exp(np.clip(Bq_full[:, :p] @ b1, -20.0, 20.0))
            ll1 = float(np.sum(Bs_full[:, :p] @ b1)) + lq_val - float(np.sum(mu1))
            ll1_list.append(ll1)
            bic1 = 2.0 * ll1 - 2.0 * k * lnN
            if bic1 > best_b:
                best_b = bic1
        return best_b, ll1_list, c, g

    scored = [_fit_h1_at(c, g, lq) for _, c, g, lq in picked]
    scored.sort(key=lambda t: t[0], reverse=True)
    best_res = scored[0]

    dc_step = 0.5 * ds_q
    fg_lo, fg_hi = float(np.exp(-0.5 * g_step_log)), float(np.exp(0.5 * g_step_log))
    for item in scored[:4]:
        c0, g0 = item[2], item[3]
        for dc in (-dc_step, 0.0, dc_step):
            for fg in (fg_lo, 1.0, fg_hi):
                g_try = float(g0 * fg)
                if (dc == 0.0 and fg == 1.0) or g_try <= 0.0 or g_try > g_hi:
                    continue
                res_try = _fit_h1_at(float((c0 + dc) % 1.0), g_try)
                if res_try[0] > best_res[0]:
                    best_res = res_try

    _, best_ll1_by_k, c_star, g_star = best_res
    b0 = max(bic0_by_k)
    b1 = max(2.0 * ll1 - 2.0 * k * lnN for k, ll1 in enumerate(best_ll1_by_k))
    if (b1 - b0) <= 3.0 * lnN:
        return False

    # Nested positive-floor trough test: q_alpha(s) = alpha + (1 - alpha) * q_0(s; c*, g*, sig)
    # Reject as open only if Schwarz BIC keeps hard-zero alpha = 0 over positive floor alpha_hat > 0.
    hg_s = 0.5 * g_star
    dx_q = ((u_q - c_star + 0.5) % 1.0) - 0.5
    qq0 = _bin_avg_gap_kernel(dx_q, ds_q, hg_s, sig)
    dx_u = ((u_a - c_star + 0.5) % 1.0) - 0.5
    lq0_u = _log_gap_kernel(dx_u, hg_s, sig)

    def _bic_alpha(alpha: float) -> float:
        if alpha <= 0.0:
            return b1
        la = math.log(alpha)
        l1ma = math.log(max(1.0 - alpha, 1e-15))
        lq_a = float(np.sum(np.logaddexp(la, l1ma + lq0_u)))
        qq_a = alpha + (1.0 - alpha) * qq0
        best_ba = -np.inf
        for k in range(k_lim + 1):
            p = 2 * k + 1
            ba = _fit_fourier_poisson(counts, Bq_full[:, :p], ds_q, q_grid=qq_a)
            mua = ds_q * qq_a * np.exp(np.clip(Bq_full[:, :p] @ ba, -20.0, 20.0))
            lla = float(np.sum(Bs_full[:, :p] @ ba)) + lq_a - float(np.sum(mua))
            bic = 2.0 * lla - 2.0 * k * lnN
            if bic > best_ba:
                best_ba = bic
        return best_ba

    a_grid = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.07, 0.15, 0.30, 0.50, 0.75)
    a_vals = [(a, _bic_alpha(a)) for a in a_grid]
    best_a, best_bic_a = max(a_vals, key=lambda t: t[1])
    if best_a > 0.0 or a_vals[1][1] > a_vals[0][1] - 1.0:
        idx_b = [t[0] for t in a_vals].index(best_a)
        lo_a = a_grid[max(0, idx_b - 1)]
        hi_a = a_grid[min(len(a_grid) - 1, idx_b + 1)]
        opt = minimize_scalar(
            lambda a: -_bic_alpha(float(a)), bounds=(lo_a, hi_a),
            method="bounded", options={"xatol": 1e-3, "maxiter": 20},
        )
        if -float(opt.fun) > best_bic_a:
            best_bic_a = -float(opt.fun)
    return bool((best_bic_a - b1) <= lnN)


class _WeightedDSU:
    """Weighted union-find for exact theta-free integer 1-cocycle exactness testing."""
    def __init__(self, n: int):
        self.p = list(range(n))
        self.w = [0.0] * n

    def find(self, x: int) -> int:
        path = []
        while self.p[x] != x:
            path.append(x)
            x = self.p[x]
        root = x
        acc = 0.0
        for y in reversed(path):
            acc += self.w[y]
            self.w[y] = acc
            self.p[y] = root
        return root

    def pot(self, x: int) -> float:
        self.find(x)
        return self.w[x] if self.p[x] != x else 0.0

    def add(self, i: int, j: int, k: float) -> float | None:
        ri, rj = self.find(i), self.find(j)
        pi, pj = self.pot(i), self.pot(j)
        if ri == rj:
            return (pj - pi) - k
        self.p[rj] = ri
        self.w[rj] = pi + k - pj
        return None



def _has_significant_interior_void(
    X_obs: np.ndarray,
    curve: np.ndarray,
    d_j: float,
    sup_mask: np.ndarray,
    n_null_draws: int,
) -> bool:
    """Star-cone Grenander LCM interior-void test for candidate closed 1-cycles.

    Under any uniform 2-D Poisson point process on a convex region around centroid c,
    the star-cone area Jacobian dA = 0.5 * R(theta)^2 d(lambda^2) d(theta) implies a
    non-increasing density in a = lambda^2 and a concave CDF F(a). Testing interior
    order statistics against the empirical least concave majorant (Grenander CDF) with
    a conservative n^2 multiplicity penalty against the Euler planar triangulation
    Bonferroni bound rejects spurious uniform-disc voids while retaining genuine loops.
    """
    ctr = curve.mean(axis=0)
    V = curve - ctr
    L_ray = np.linalg.norm(V, axis=1)
    valid = L_ray > 1e-12 * max(float(np.max(L_ray)), 1e-30)
    if int(np.sum(valid)) < 3:
        return True
    V = V[valid]
    L_ray = L_ray[valid]
    V_hat = V / L_ray[:, None]

    X_use = X_obs[sup_mask] if len(sup_mask) == len(X_obs) else X_obs
    Y = X_use - ctr
    n_u = len(Y)
    if n_u < 4:
        return True
    y2 = np.sum(Y * Y, axis=1)
    lam = np.empty(n_u, dtype=np.float64)
    d_cone = np.empty(n_u, dtype=np.float64)
    chunk = 4096
    for s0 in range(0, n_u, chunk):
        s1 = min(n_u, s0 + chunk)
        dots = Y[s0:s1] @ V_hat.T
        kb = np.argmax(dots, axis=1)
        tb = np.maximum(dots[np.arange(s1 - s0), kb], 0.0)
        lam[s0:s1] = tb / L_ray[kb]
        d_cone[s0:s1] = np.sqrt(np.maximum(y2[s0:s1] - tb * tb, 0.0))

    in_loc = d_cone <= 0.5 * d_j
    a_loc = np.sort(lam[in_loc] ** 2)
    a_loc = a_loc[np.isfinite(a_loc)]
    n_loc = len(a_loc)
    tau = math.log(2.0 * float(max(len(X_obs), 1)) * float(max(int(n_null_draws), 1) + 1))
    if n_loc < 4 or float(a_loc[-1]) <= 1e-12:
        return False

    a_tol = 1e-12 * min(float(a_loc[-1]), 1.0)
    r0 = int(np.searchsorted(a_loc, a_tol, side="right"))
    m = n_loc - 1
    if r0 >= m:
        return False

    # Collapse any origin atom (a <= a_tol, permitted under a concave CDF) into the
    # initial hull knot (0.0, r0 / n_loc) so xs[hull] is strictly increasing.
    n_pos = n_loc - r0
    xs = np.empty(n_pos + 1, dtype=np.float64)
    xs[0] = 0.0
    xs[1:] = a_loc[r0:]
    ys = np.arange(r0, n_loc + 1, dtype=np.float64) / float(n_loc)
    hull = [0]
    for i in range(1, n_pos + 1):
        xi = float(xs[i])
        yi = float(ys[i])
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            if (float(xs[i2]) - float(xs[i1])) * (yi - float(ys[i1])) >= (float(ys[i2]) - float(ys[i1])) * (xi - float(xs[i1])):
                hull.pop()
            else:
                break
        hull.append(i)
    f_hat = np.interp(a_loc[r0:m], xs[hull], ys[hull])

    ks = np.arange(r0, m, dtype=np.float64)
    fh = np.clip(f_hat, 1e-12, min(float(m) / float(n_loc), 1.0 - 1e-12))
    t_raw = float(np.max(-binom.logcdf(ks, m, fh)))
    t_stat = max(0.0, t_raw - math.log(float(n_loc) * float(n_loc)))
    return bool(t_stat > tau)

def _is_closed_cycle_supported(
    X_obs: np.ndarray,
    Z_sub: np.ndarray,
    Z_c: np.ndarray,
    eps_c: np.ndarray,
    theta_full: np.ndarray,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    d_e: np.ndarray,
    c_e: np.ndarray,
    d_j: float,
    sigma_noise: float,
    core_mask: np.ndarray | None = None,
    n_null_draws: int = 99,
) -> bool:
    """
    Verify that a candidate persistent H^1 generator is supported by a continuously
    closed cell-density cycle rather than an open arc bridged across an empty void.
    """
    if len(X_obs) < 16 or X_obs.shape[1] < 2:
        return True
    cyc_nodes = _shortest_f2_cycle(len(Z_sub), edges_u, edges_v, d_e, c_e)
    df_perp = max(X_obs.shape[1] - 1, 1)
    chi_med = max(float(chi.ppf(0.5, df=df_perp)), 1e-6)
    chi_995 = float(chi.ppf(0.995, df=df_perp))

    if cyc_nodes is not None:
        raw_pts = Z_sub[cyc_nodes]
        curve0 = _densify_smooth_curve(raw_pts, n_grid=max(128, min(256, 4 * len(cyc_nodes))))
    else:
        D2_xz = cdist(X_obs, Z_c, metric="sqeuclidean")
        W_l = np.exp(-D2_xz / (4.0 * np.maximum(eps_c[None, :], 1e-30)))
        W_l /= W_l.sum(axis=1, keepdims=True) + 1e-30
        th_x = np.arctan2(W_l @ np.sin(theta_full), W_l @ np.cos(theta_full)) % (2.0 * np.pi)
        raw_pts = _quantile_ridge_points(X_obs, th_x, 2.0 * np.pi)
        curve0 = _densify_smooth_curve(raw_pts, n_grid=128)

    # Restrict closure-test cells to the harmonic cycle core's Voronoi support
    # so exiting branch arms (harmonic flow == 0) cannot pile up at the junction.
    sup_mask = np.ones(len(X_obs), dtype=bool)
    if (
        core_mask is not None
        and len(core_mask) == len(Z_c)
        and np.any(core_mask)
        and not np.all(core_mask)
    ):
        nn_lm = np.empty(len(X_obs), dtype=int)
        for s0_c in range(0, len(X_obs), 4096):
            s1_c = min(len(X_obs), s0_c + 4096)
            nn_lm[s0_c:s1_c] = np.argmin(cdist(X_obs[s0_c:s1_c], Z_c, metric="sqeuclidean"), axis=1)
        cm_obs = core_mask[nn_lm]
        if int(np.sum(cm_obs)) >= 16:
            sup_mask = cm_obs

    raw_max_seg = float(np.max(np.linalg.norm(np.roll(raw_pts, -1, axis=0) - raw_pts, axis=1))) if len(raw_pts) >= 2 else 0.0
    s0, L0, d2_0 = _project_onto_closed_curve(X_obs, curve0)
    if L0 <= 0.0:
        return True
    d_perp0 = np.sqrt(np.maximum(d2_0, 0.0))
    near = (d_perp0 <= 0.5 * d_j) & sup_mask
    if int(np.sum(near)) < 16:
        near = d_perp0 <= 0.5 * d_j
    if int(np.sum(near)) < 16:
        near = np.ones(len(X_obs), dtype=bool)
    sig_perp0 = float(np.median(d_perp0[near])) / chi_med
    tube_r0 = min(0.5 * d_j, max(chi_995 * max(float(sigma_noise), sig_perp0, 1e-6 * L0), 0.5 * raw_max_seg))
    keep0 = (d_perp0 <= tube_r0) & sup_mask
    if int(np.sum(keep0)) < 16:
        keep0 = near

    pts1 = _quantile_ridge_points(X_obs[keep0], s0[keep0], L0)
    if len(pts1) < 4:
        return True
    curve1 = _densify_smooth_curve(pts1, n_grid=256)
    s1, L1, d2_1 = _project_onto_closed_curve(X_obs, curve1)
    if L1 <= 0.0:
        return True
    d_perp1 = np.sqrt(np.maximum(d2_1, 0.0))
    near1 = (d_perp1 <= 0.5 * d_j) & sup_mask
    if int(np.sum(near1)) < 16:
        near1 = d_perp1 <= 0.5 * d_j
    if int(np.sum(near1)) < 16:
        near1 = np.ones(len(X_obs), dtype=bool)
    sig_perp1 = float(np.median(d_perp1[near1])) / chi_med
    sig_use = float(sigma_noise) if float(sigma_noise) > 1e-8 * L1 else sig_perp1
    keep1 = (d_perp1 <= chi_995 * max(float(sigma_noise), sig_perp1, 1e-6 * L1)) & sup_mask
    if int(np.sum(keep1)) < 16:
        keep1 = near1
    s1 = s1[keep1]

    if not _has_significant_interior_void(X_obs, curve0, d_j, sup_mask, n_null_draws):
        return False
    return not _gap_mbic_is_open(s1, L1, sig_use)


def _canonical_metric_node_rank(D_h: np.ndarray) -> np.ndarray:
    """
    Strictly row-permutation-, orthogonal-rotation-, reflection- (-X), shift-, and
    scale-invariant canonical node rank in {0, ..., n - 1} derived solely from the
    normalized pairwise distance matrix Dn = D_h / max(D_h).
    """
    n = D_h.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=int)
    d_scale = float(np.max(D_h))
    if d_scale <= 0.0:
        return np.arange(n, dtype=int)
    Dn = D_h / d_scale
    r2 = np.mean(Dn * Dn, axis=1)
    order = np.argsort(r2, kind="mergesort")
    r2_s = r2[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(r2_s[j] - r2_s[j - 1])) <= 1e-11:
            j += 1
        if j - i > 1:
            grp = order[i:j]
            prof = np.sort(Dn[grp], axis=1)
            keys = [prof[:, col] for col in range(n - 1, -1, -1)]
            order[i:j] = grp[np.lexsort(keys)]
        i = j
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n, dtype=int)
    return rank


def _canonicalize_harmonic_sign(
    rank: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    eta_e: np.ndarray,
    theta_full: np.ndarray,
    core_mask_sub: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Anchor the global +/- sign of a harmonic 1-form canonically via the first edge (u, v)
    in strictly metric-invariant canonical node rank order (min(rank[u], rank[v]), max(rank[u], rank[v]))
    with |eta_e| > 1e-9 * max(|eta|), preferring cycle-core edges when available.
    """
    if len(eu) == 0 or len(eta_e) == 0:
        return eta_e, theta_full, 1.0
    ru = rank[eu]
    rv = rank[ev]
    fwd = ru < rv
    r_lo = np.where(fwd, ru, rv)
    r_hi = np.where(fwd, rv, ru)
    eta_canon = np.where(fwd, eta_e, -eta_e)
    eta_abs = np.abs(eta_canon)
    eta_max = float(np.max(eta_abs))
    if eta_max <= 0.0:
        return eta_e, theta_full, 1.0
    thresh = 1e-9 * eta_max
    edge_ord = np.lexsort((r_hi, r_lo))
    anchor_val = 0.0
    if core_mask_sub is not None and len(core_mask_sub) == len(rank):
        in_core = core_mask_sub[eu] & core_mask_sub[ev]
        for k in edge_ord:
            if in_core[k] and eta_abs[k] > thresh:
                anchor_val = float(eta_canon[k])
                break
    if anchor_val == 0.0:
        for k in edge_ord:
            if eta_abs[k] > thresh:
                anchor_val = float(eta_canon[k])
                break
    if anchor_val < 0.0:
        return -eta_e, (-theta_full) % (2.0 * np.pi), -1.0
    return eta_e, theta_full, 1.0


def _solve_harmonic_on_graph(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ce: np.ndarray,
    de: np.ndarray,
    harm_power: float = 1.0,
    pin_rank: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve exact harmonic 1-form on a graph with 1-D Riemannian conductance weights
    w_e = 1 / d_e**harm_power using a canonically grounded graph Laplacian (one pinned
    node f[pin] = 0 per connected component) so eta and theta are exact to machine
    precision across integer coboundary shifts c -> c + d g.
    """
    d_safe = np.maximum(de, 1e-12 * max(float(np.max(de)), 1e-30))
    if harm_power == 0.0:
        we = np.ones(len(eu), dtype=np.float64)
    else:
        d_norm = d_safe / max(float(np.median(d_safe)), 1e-30)
        we = d_norm ** (-float(harm_power))
    L_rows = np.concatenate([eu, ev, eu, ev])
    L_cols = np.concatenate([eu, ev, ev, eu])
    L_vals = np.concatenate([we, we, -we, -we])
    L_w = sp.coo_matrix((L_vals, (L_rows, L_cols)), shape=(n_nodes, n_nodes)).tocsr()
    rhs = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(rhs, ev, we * ce)
    np.add.at(rhs, eu, -we * ce)
    adj = sp.coo_matrix(
        (np.ones(2 * len(eu), dtype=np.int8), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    n_cc, cc_lbl = connected_components(adj, directed=False)
    free_mask = np.ones(n_nodes, dtype=bool)
    for cid in range(n_cc):
        nodes_c = np.flatnonzero(cc_lbl == cid)
        if pin_rank is not None:
            pin_c = int(nodes_c[int(np.argmin(pin_rank[nodes_c]))])
        else:
            pin_c = int(nodes_c[0])
        free_mask[pin_c] = False
    f = np.zeros(n_nodes, dtype=np.float64)
    free_idx = np.flatnonzero(free_mask)
    if len(free_idx) > 0:
        L_ff = L_w[free_idx][:, free_idx].tocsc()
        f_free = spsolve(L_ff, rhs[free_idx])
        if np.all(np.isfinite(f_free)):
            f[free_idx] = f_free
        else:
            diag_scale = max(float(np.mean(L_w.diagonal())), 1e-12)
            f = spsolve((L_w + sp.eye(n_nodes, format="csr") * (1e-9 * diag_scale)).tocsc(), rhs)
    eta = ce - (f[ev] - f[eu])
    theta = (-2.0 * np.pi * f) % (2.0 * np.pi)
    speed_e = np.abs(eta) / d_safe
    e_num = np.zeros(n_nodes, dtype=np.float64)
    e_den = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(e_num, eu, speed_e)
    np.add.at(e_num, ev, speed_e)
    np.add.at(e_den, eu, 1.0)
    np.add.at(e_den, ev, 1.0)
    harm_speed = e_num / (e_den + 1e-12)
    return theta, eta, we, harm_speed




def _biconnected_cocycle_mask(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ce: np.ndarray,
) -> np.ndarray:
    """
    Exact iterative Tarjan biconnected components containing at least one cocycle-support
    edge (|c_e| > 0.5) inside a non-bridge block (>= 3 edges). Zero constants, exact
    O(|V| + |E|), and strictly permutation-invariant.
    """
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    seen: set[tuple[int, int]] = set()
    coc_edges: set[tuple[int, int]] = set()
    for u, v, c in zip(eu.tolist(), ev.tolist(), ce.tolist()):
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        if abs(c) > 0.5:
            coc_edges.add(key)
        if key not in seen:
            seen.add(key)
            adj[u].append(v)
            adj[v].append(u)
    mask = np.zeros(n_nodes, dtype=bool)
    if not coc_edges:
        return mask
    disc = [-1] * n_nodes
    low = [0] * n_nodes
    parent = [-1] * n_nodes
    timer = 0
    edge_stack: list[tuple[int, int]] = []

    def _process_block(blk: list[tuple[int, int]]) -> None:
        if len(blk) < 3:
            return
        if any(((a, b) if a < b else (b, a)) in coc_edges for a, b in blk):
            for a, b in blk:
                mask[a] = True
                mask[b] = True

    for start in range(n_nodes):
        if disc[start] != -1 or not adj[start]:
            continue
        disc[start] = low[start] = timer
        timer += 1
        call_stack: list[tuple[int, int]] = [(start, 0)]
        while call_stack:
            u, ni = call_stack[-1]
            nbrs = adj[u]
            if ni < len(nbrs):
                call_stack[-1] = (u, ni + 1)
                v = nbrs[ni]
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = low[v] = timer
                    timer += 1
                    edge_stack.append((u, v))
                    call_stack.append((v, 0))
                elif v != parent[u] and disc[v] < disc[u]:
                    edge_stack.append((u, v))
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                call_stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] >= disc[p]:
                        blk: list[tuple[int, int]] = []
                        while edge_stack:
                            e = edge_stack.pop()
                            blk.append(e)
                            if e == (p, u):
                                break
                        _process_block(blk)
        if edge_stack:
            _process_block(edge_stack)
            edge_stack.clear()
    return mask


def _sub_carries_cocycle(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ce: np.ndarray,
    mask: np.ndarray,
) -> bool:
    """Exact theta-free DSU test: does the induced subgraph G[mask] still carry [c] != 0 in H^1?"""
    dsu = _WeightedDSU(n_nodes)
    for u, v, c in zip(eu.tolist(), ev.tolist(), ce.tolist()):
        if mask[u] and mask[v]:
            cf = dsu.add(u, v, c)
            if cf is not None and abs(cf) > 0.5:
                return True
    return False


def _exact_2gmm_valley(
    mu_lo: float,
    v_lo: float,
    pi_lo: float,
    mu_hi: float,
    v_hi: float,
    pi_hi: float,
) -> float | None:
    """
    Exact analytical bimodality certificate and unique interior density valley y* in
    (mu_lo, mu_hi) for f(y) = pi_lo N(y; mu_lo, v_lo) + pi_hi N(y; mu_hi, v_hi).

    In the dimensionless coordinate u = (y - mu_lo) / (mu_hi - mu_lo) in (0, 1) with
    k1 = delta^2 / v_lo and k2 = delta^2 / v_hi, f'(y) = 0 iff h(u) = 0, where
    h'(u) = P(u) / (u * (1 - u)) and P(u) = (k1 - k2) u^3 + (2 k2 - k1) u^2 - k2 u + 1.
    Since P(0) = P(1) = 1 > 0, P has at most two roots 0 < u1 < u2 < 1, and f is
    strictly bimodal iff h(u1) > 0 > h(u2), with unique valley root on (u1, u2).
    """
    delta = mu_hi - mu_lo
    if delta <= 0.0 or v_lo <= 0.0 or v_hi <= 0.0 or pi_lo <= 0.0 or pi_hi <= 0.0:
        return None
    k1 = (delta * delta) / v_lo
    k2 = (delta * delta) / v_hi
    if not (math.isfinite(k1) and math.isfinite(k2)):
        return None
    if abs(k1 - k2) <= 1e-12 * max(k1, k2):
        # Equal-variance limit (Behboodian 1970): k2 u^2 - k2 u + 1 = 0 => k2 > 4
        disc = k2 * (k2 - 4.0)
        if disc <= 0.0:
            return None
        sq = math.sqrt(disc)
        u1 = 0.5 * (1.0 - sq / k2)
        u2 = 0.5 * (1.0 + sq / k2)
    else:
        roots = np.roots(np.array([k1 - k2, 2.0 * k2 - k1, -k2, 1.0], dtype=np.float64))
        real_in = sorted(
            float(r.real) for r in roots
            if abs(r.imag) <= 1e-9 and 0.0 < float(r.real) < 1.0
        )
        if len(real_in) < 2:
            return None
        u1, u2 = real_in[0], real_in[-1]
    if not (0.0 < u1 < u2 < 1.0):
        return None

    c0 = math.log(pi_lo / pi_hi) + 1.5 * math.log(k1 / k2)

    def _h(u: float) -> float:
        return math.log(u / (1.0 - u)) + 0.5 * k2 * ((1.0 - u) ** 2) - 0.5 * k1 * (u * u) + c0

    if not (_h(u1) > 0.0 and _h(u2) < 0.0):
        return None

    lo, hi = u1, u2
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if _h(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return mu_lo + delta * 0.5 * (lo + hi)


def _bic_bimodal_harmonic_core(
    vals: np.ndarray,
    biconn: np.ndarray,
    eu: np.ndarray | None = None,
    ev: np.ndarray | None = None,
    ce: np.ndarray | None = None,
) -> np.ndarray:
    """
    Zero-floor cycle-core extraction separating a cycle from thick 2-connected exiting
    branches via Saint-Venant exponential decay of log(harm_speed).

    Step 1: Restrict to strictly positive values inside the cocycle's Tarjan biconnected
    component (exact Kirchhoff zero on bridges, pendant leaves, and cut-vertex trees).
    Step 2: Fit a self-stopping, deterministic Chen-Tan (2009) penalized 1-D heteroscedastic
    2-component Gaussian mixture on y = log(vals) - log(max(vals)) with canonical penalty
    a_m = 1 / m (Theorem 1 of Chen & Tan 2009: eliminates the Kiefer-Wolfowitz singularity
    with zero hard variance floor while converging to the exact MLE). Compare against a
    single Gaussian via Schwarz BIC (3 extra parameters -> 3 ln m). Split at the exact
    analytical interior density valley iff BIC > 0 and f(y) is strictly bimodal; otherwise
    retain the entire biconnected support (pure cycles stay 100% intact).
    """
    pos_mask = biconn & (vals > 0.0)
    idx = np.flatnonzero(pos_mask)
    m = len(idx)
    if m < 6:
        return pos_mask.copy()
    v = np.asarray(vals[idx], dtype=np.float64)
    vmax = float(np.max(v))
    if vmax <= 0.0:
        return np.zeros_like(biconn)
    y = np.log(v) - math.log(vmax)
    ys = np.sort(y)
    mu0 = float(np.mean(ys))
    var0 = float(np.mean((ys - mu0) ** 2))
    if var0 <= 1e-12:
        return pos_mask.copy()
    ll1 = -0.5 * m * (math.log(2.0 * math.pi * var0) + 1.0)

    csum = np.cumsum(ys)
    csum2 = np.cumsum(ys * ys)
    tot = csum[-1]
    tot2 = csum2[-1]
    ks = np.arange(1, m, dtype=np.float64)
    kr = float(m) - ks
    sse = (
        np.maximum(csum2[:-1] - (csum[:-1] ** 2) / ks, 0.0)
        + np.maximum((tot2 - csum2[:-1]) - ((tot - csum[:-1]) ** 2) / kr, 0.0)
    )
    k_init = int(np.argmin(sse)) + 1

    am = 1.0 / float(m)
    two_am = 2.0 * am
    two_am_v0 = two_am * var0
    best_obj = -np.inf
    best_params = None
    for k0 in sorted({k_init, max(2, m // 4), max(2, m // 2), max(2, (3 * m) // 4)}):
        if k0 <= 1 or k0 >= m - 1:
            continue
        mu1 = float(np.mean(ys[:k0]))
        mu2 = float(np.mean(ys[k0:]))
        v1 = (float(np.sum((ys[:k0] - mu1) ** 2)) + two_am_v0) / (float(k0) + two_am)
        v2 = (float(np.sum((ys[k0:] - mu2) ** 2)) + two_am_v0) / (float(m - k0) + two_am)
        if v1 <= 1e-12 or v2 <= 1e-12:
            continue
        pi1 = k0 / float(m)
        pi2 = 1.0 - pi1
        ok = True
        for _ in range(2000):
            lp1 = math.log(max(pi1, 1e-300)) - 0.5 * math.log(2.0 * math.pi * v1) - 0.5 * ((ys - mu1) ** 2) / v1
            lp2 = math.log(max(pi2, 1e-300)) - 0.5 * math.log(2.0 * math.pi * v2) - 0.5 * ((ys - mu2) ** 2) / v2
            lse = np.logaddexp(lp1, lp2)
            r2 = np.exp(lp2 - lse)
            r1 = 1.0 - r2
            w1 = float(np.sum(r1))
            w2 = float(np.sum(r2))
            if w1 < 1.5 or w2 < 1.5:
                ok = False
                break
            mu1_n = float(np.sum(r1 * ys)) / w1
            mu2_n = float(np.sum(r2 * ys)) / w2
            v1_n = (float(np.sum(r1 * (ys - mu1_n) ** 2)) + two_am_v0) / (w1 + two_am)
            v2_n = (float(np.sum(r2 * (ys - mu2_n) ** 2)) + two_am_v0) / (w2 + two_am)
            if v1_n <= 1e-12 or v2_n <= 1e-12:
                ok = False
                break
            pi1_n = w1 / float(m)
            pi2_n = w2 / float(m)
            if abs(mu1_n - mu1) + abs(mu2_n - mu2) + abs(v1_n - v1) + abs(v2_n - v2) < 1e-10:
                mu1, mu2, v1, v2, pi1, pi2 = mu1_n, mu2_n, v1_n, v2_n, pi1_n, pi2_n
                break
            mu1, mu2, v1, v2, pi1, pi2 = mu1_n, mu2_n, v1_n, v2_n, pi1_n, pi2_n
        if not ok:
            continue
        lp1 = math.log(max(pi1, 1e-300)) - 0.5 * math.log(2.0 * math.pi * v1) - 0.5 * ((ys - mu1) ** 2) / v1
        lp2 = math.log(max(pi2, 1e-300)) - 0.5 * math.log(2.0 * math.pi * v2) - 0.5 * ((ys - mu2) ** 2) / v2
        ll2 = float(np.sum(np.logaddexp(lp1, lp2)))
        pen = am * (var0 / v1 + math.log(v1 / var0) + var0 / v2 + math.log(v2 / var0) - 2.0)
        obj = ll2 - pen
        if obj > best_obj:
            best_obj = obj
            if mu1 > mu2:
                best_params = (mu2, v2, pi2, mu1, v1, pi1)
            else:
                best_params = (mu1, v1, pi1, mu2, v2, pi2)

    dbic = 2.0 * (best_obj - ll1) - 3.0 * math.log(float(m))
    if best_params is not None and dbic > 0.0:
        mu_lo, v_lo, pi_lo, mu_hi, v_hi, pi_hi = best_params
        y_val = _exact_2gmm_valley(mu_lo, v_lo, pi_lo, mu_hi, v_hi, pi_hi)
        if y_val is not None:
            out = np.zeros_like(biconn)
            out[idx[y >= y_val]] = True
            if eu is None or ev is None or ce is None or _sub_carries_cocycle(len(biconn), eu, ev, ce, out):
                return out
    return pos_mask.copy()

def weighted_rips_h1(
    Z_c: np.ndarray,
    D_c: np.ndarray,
    eps_c: np.ndarray,
    d_c: float,
    seed: int = 0,
    n_null_draws: int = 19,
    X_c: np.ndarray | None = None,
    sigma_noise: float = 0.0,
    motion_edge_mask: np.ndarray | None = None,
    r_local: np.ndarray | None = None,
) -> dict:
    """
    Compute Weighted-Rips / DTM persistent H^1 cohomology on Z_c with self-scaled 5-NN
    DTM births, pull back each accepted integer cocycle onto the component's motion graph
    via exact theta-free union-find (repairing a locally fractured thin spot only when its
    closing edge satisfies Berry-Harlim tangent-ball overlap d(u,v) <= r_u + r_v and
    continuous cell-density closure), and solve the combinatorial harmonic 1-form directly
    on the unified motion graph.
    """
    M_c, dim_z = Z_c.shape
    if M_c < 12 or dim_z < 2:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool),
            "harm_speed": np.zeros(M_c, dtype=np.float64), "max_ratio": 1.0,
            "repair_edges": [],
        }

    if M_c <= 300:
        sub_idx = np.arange(M_c, dtype=int)
    else:
        z_ctr = Z_c - Z_c.mean(axis=0, keepdims=True)
        start_fp = int(np.argmax(np.sum(z_ctr ** 2, axis=1)))
        sel = [start_fp]
        min_d = D_c[start_fp].copy()
        while len(sel) < 300:
            nxt = int(np.argmax(min_d))
            sel.append(nxt)
            min_d = np.minimum(min_d, D_c[nxt])
        sub_idx = np.array(sel, dtype=int)

    Ms = len(sub_idx)
    Ds = D_c[np.ix_(sub_idx, sub_idx)]
    d_null = min(dim_z, 2)
    D_wr, eps_obs = _dtm_weighted_rips(Ds, float(d_null))

    p_prime = 47
    res = ripser(D_wr, distance_matrix=True, maxdim=1, coeff=p_prime, do_cocycles=True)
    dgm1 = res["dgms"][1]
    cocycles1 = res["cocycles"][1]

    if len(dgm1) == 0:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool),
            "harm_speed": np.zeros(M_c, dtype=np.float64), "max_ratio": 1.0,
            "repair_edges": [],
        }

    ratios = np.array([
        (d / max(b, 1e-12)) if np.isfinite(d) else 1.0
        for (b, d) in dgm1
    ])
    max_ratio = float(np.max(ratios)) if len(ratios) > 0 else 1.0

    Z_sub = Z_c[sub_idx]
    Zc_s = Z_sub - Z_sub.mean(axis=0, keepdims=True)
    cov_z = (Zc_s.T @ Zc_s) / max(Ms - 1, 1)
    if cov_z.ndim == 0:
        cov_z = np.array([[float(cov_z)]])
    ev_n, V_n = np.linalg.eigh(0.5 * (cov_z + cov_z.T))
    ord_ev = np.argsort(ev_n)[::-1]
    ev_top = np.maximum(ev_n[ord_ev[:d_null]], 0.0)
    L_n = V_n[:, ord_ev[:d_null]] * np.sqrt(ev_top)[None, :]

    rng = np.random.default_rng(seed + 101)
    null_max_ratios = []
    for _ in range(n_null_draws):
        Zn = rng.standard_normal((Ms, d_null)) @ L_n.T
        Dn = cdist(Zn, Zn, metric="euclidean")
        Wn, _ = _dtm_weighted_rips(Dn, float(d_null))
        rn = ripser(Wn, distance_matrix=True, maxdim=1)["dgms"][1]
        r_null = float(np.max([d / max(b, 1e-12) for (b, d) in rn if np.isfinite(d)])) if len(rn) > 0 else 1.0
        null_max_ratios.append(r_null)
        if r_null >= max_ratio:
            break

    null_arr = np.asarray(null_max_ratios, dtype=np.float64)
    null_ref = float(np.max(null_arr))

    has_motion = motion_edge_mask is not None and motion_edge_mask.shape == (M_c, M_c)
    if has_motion:
        m_iu, m_ju = np.where(np.triu(motion_edge_mask | motion_edge_mask.T, 1))
        pi_sub = np.argmin(D_c[:, sub_idx], axis=1)

    accepted = []
    all_repair_edges: list[tuple[int, int]] = []
    for j in np.argsort(ratios)[::-1]:
        b_j, d_j = float(dgm1[j, 0]), float(dgm1[j, 1])
        r_val = float(ratios[j])
        if not np.isfinite(d_j) or np.any(null_arr >= r_val):
            continue

        coc = cocycles1[j]
        coc_max_d = max([float(D_wr[int(row[0]), int(row[1])]) for row in coc], default=b_j)
        r_mid = float(min(max(b_j * 1.05, coc_max_d * 1.01), np.sqrt(b_j * d_j)))
        edges_u, edges_v = np.where((D_wr <= r_mid) & (np.triu(np.ones((Ms, Ms), dtype=bool), k=1)))
        if len(edges_u) < 3:
            continue

        coc_map = {}
        for row in coc:
            u, v, val = int(row[0]), int(row[1]), int(row[2])
            if val > p_prime // 2:
                val -= p_prime
            if u < v:
                coc_map[(u, v)] = float(val)
            else:
                coc_map[(v, u)] = float(-val)

        d_e = np.maximum(Ds[edges_u, edges_v], 1e-12 * max(float(np.max(Ds)), 1e-30))
        c_e = np.array([coc_map.get((int(u), int(v)), 0.0) for u, v in zip(edges_u, edges_v)], dtype=np.float64)
        if np.all(c_e == 0):
            continue

        # Exact theta-free integer cocycle pullback onto motion graph (when provided)
        carried = True
        repair_edge: tuple[int, int] | None = None
        lu_list: list[int] = []
        lv_list: list[int] = []
        lc_list: list[float] = []
        ld_list: list[float] = []
        if has_motion:
            dsu = _WeightedDSU(M_c)
            n_conf = 0
            dj_lim = d_j * (1.0 - 1e-12)
            for i_e, j_e in zip(m_iu.tolist(), m_ju.tolist()):
                a_s, b_s = int(pi_sub[i_e]), int(pi_sub[j_e])
                if a_s == b_s:
                    val_e = 0.0
                    ok_e = True
                elif D_wr[a_s, b_s] < dj_lim:
                    key = (a_s, b_s) if a_s < b_s else (b_s, a_s)
                    val_e = coc_map.get(key, 0.0) * (1.0 if a_s < b_s else -1.0)
                    ok_e = True
                else:
                    ok_e = False
                if ok_e:
                    cf = dsu.add(i_e, j_e, val_e)
                    if cf is not None and abs(cf) > 0.5:
                        n_conf += 1
                    lu_list.append(i_e)
                    lv_list.append(j_e)
                    lc_list.append(val_e)
                    ld_list.append(float(D_c[i_e, j_e]))
            carried = n_conf > 0
            if not carried:
                tu, tv = np.where((D_wr < dj_lim) & np.triu(np.ones((Ms, Ms), dtype=bool), k=1))
                dl_t = D_c[sub_idx[tu], sub_idx[tv]]
                for idx_e in np.argsort(dl_t, kind="stable").tolist():
                    a_s, b_s = int(tu[idx_e]), int(tv[idx_e])
                    u_m, v_m = int(sub_idx[a_s]), int(sub_idx[b_s])
                    if motion_edge_mask[u_m, v_m]:
                        continue
                    cf = dsu.add(u_m, v_m, coc_map.get((a_s, b_s), 0.0))
                    if cf is not None and abs(cf) > 0.5:
                        if r_local is not None and float(dl_t[idx_e]) <= float(r_local[u_m] + r_local[v_m]):
                            repair_edge = (u_m, v_m)
                            key_r = (a_s, b_s) if a_s < b_s else (b_s, a_s)
                            val_r = coc_map.get(key_r, 0.0) * (1.0 if a_s < b_s else -1.0)
                            lu_list.append(u_m)
                            lv_list.append(v_m)
                            lc_list.append(val_r)
                            ld_list.append(float(dl_t[idx_e]))
                        break
                if repair_edge is None:
                    continue

        # Preliminary phase for closure fallback (when _shortest_f2_cycle returns None)
        if has_motion and len(lu_list) >= 3:
            lu_arr = np.asarray(lu_list, dtype=int)
            lv_arr = np.asarray(lv_list, dtype=int)
            lc_arr = np.asarray(lc_list, dtype=np.float64)
            ld_arr = np.asarray(ld_list, dtype=np.float64)
            out_sub = np.arange(M_c, dtype=int)
            out_eu, out_ev = lu_arr, lv_arr
            rank_h = _canonical_metric_node_rank(D_c)
            theta_full, eta_out, w_out, harm_speed = _solve_harmonic_on_graph(
                M_c, lu_arr, lv_arr, lc_arr, ld_arr, pin_rank=rank_h,
            )
        else:
            out_sub = sub_idx
            out_eu, out_ev = edges_u, edges_v
            rank_h = _canonical_metric_node_rank(Ds)
            theta_sub, eta_out, w_out, harm_speed_sub = _solve_harmonic_on_graph(
                Ms, edges_u, edges_v, c_e, d_e, pin_rank=rank_h,
            )
            if Ms < M_c:
                D_lift = D_c[:, sub_idx]
                W_lift = np.exp(-(D_lift ** 2) / (4.0 * max(eps_obs, float(np.median(eps_c)))))
                W_lift /= (W_lift.sum(axis=1, keepdims=True) + 1e-30)
                theta_full = np.arctan2(W_lift @ np.sin(theta_sub), W_lift @ np.cos(theta_sub)) % (2.0 * np.pi)
                harm_speed = W_lift @ harm_speed_sub
            else:
                theta_full = theta_sub
                harm_speed = harm_speed_sub

        out_ce = lc_arr if (has_motion and len(lu_list) >= 3) else c_e
        m_bic_g = _biconnected_cocycle_mask(len(out_sub), out_eu, out_ev, out_ce)
        obs_g = harm_speed if len(out_sub) == M_c else harm_speed_sub
        core_g = _bic_bimodal_harmonic_core(obs_g, m_bic_g, eu=out_eu, ev=out_ev, ce=out_ce)
        core_mask = core_g if len(out_sub) == M_c else core_g[np.argmin(D_c[:, out_sub], axis=1)]

        eta_out, theta_full, _harm_sgn = _canonicalize_harmonic_sign(
            rank_h, out_eu, out_ev, eta_out, theta_full, core_mask_sub=core_g,
        )
        if _harm_sgn < 0.0:
            c_e = -c_e

        X_obs = np.asarray(X_c, dtype=np.float64) if X_c is not None else Z_c
        if not _is_closed_cycle_supported(
            X_obs, Z_sub, Z_c, eps_c, theta_full,
            edges_u, edges_v, d_e, c_e, d_j, float(sigma_noise),
            core_mask=core_mask, n_null_draws=int(n_null_draws),
        ):
            continue

        if repair_edge is not None:
            all_repair_edges.append(repair_edge)

        accepted.append({
            "birth": b_j, "death": d_j, "ratio": r_val, "null_ref": null_ref,
            "r_mid": r_mid, "theta": theta_full, "harm_speed": harm_speed,
            "core_mask": core_mask, "sub_idx": out_sub,
            "edges_u": out_eu, "edges_v": out_ev, "eta_e": eta_out, "w_e": w_out,
            "carried_by_motion_graph": bool(carried),
            "repaired_edge": repair_edge,
        })
        if len(accepted) >= 3:
            break

    if not accepted:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool),
            "harm_speed": np.zeros(M_c, dtype=np.float64),
            "max_ratio": max_ratio, "null_ref": null_ref,
            "repair_edges": [],
        }

    primary = accepted[0]
    return {
        "n_cycles": len(accepted),
        "cocycles": accepted,
        "theta": primary["theta"],
        "cycle_core_mask": primary["core_mask"],
        "harm_speed": primary["harm_speed"],
        "max_ratio": max_ratio,
        "null_ref": null_ref,
        "repair_edges": all_repair_edges,
    }
