"""
Geodesic Entropic Unbalanced Transport (WFR / Schrodinger Bridge) and
Velocity Prior Calibration for Rheon.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.linalg import eigh
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh, spsolve
from scipy.spatial.distance import squareform
from scipy.stats import f as _sp_f, gamma as _sp_gamma

from .geometry import _DENSE_EIGH_MAX


def _spanning_face_basis(
    D: np.ndarray,
) -> tuple[np.ndarray, float, Optional[np.ndarray]]:
    """
    Compute the exact union of all minimum spanning trees (the cophenetic face
    where D[u, v] == U[u, v] for the subdominant ultrametric U) and the exact
    MST bottleneck height.

    Precondition: D is finite, symmetric, non-negative, with an exact 0.0 diagonal.
    Returns (face_mask, bottleneck, linkage_or_none), where linkage_or_none is None
    when M < 2 or the cophenetic face is complete (D is already an ultrametric).
    """
    M = D.shape[0]
    if M < 2:
        return np.zeros((M, M), dtype=bool), 0.0, None
    condensed = squareform(D, checks=False)
    link = linkage(condensed, method="single")
    bottleneck = float(link[-1, 2])
    face_condensed = condensed == cophenet(link)
    face = squareform(face_condensed, checks=False).astype(bool, copy=False)
    if bool(np.all(face_condensed)):
        return face, bottleneck, None
    return face, bottleneck, link


def _exact_geodesic_costs(
    D: np.ndarray,
    mask: np.ndarray,
    link: Optional[np.ndarray],
) -> np.ndarray:
    """
    Exact undirected all-pairs shortest-path distances on (D, mask) with zero-length
    edges preserved via zero-class contraction and exact ultrametric shortcut.

    Precondition: D is finite, symmetric, non-negative with exact 0.0 diagonal,
    and mask contains the complete cophenetic face from _spanning_face_basis(D).
    """
    M = D.shape[0]
    if link is None:
        return np.array(D, dtype=np.float64, copy=True)
    q = int(np.searchsorted(link[:, 2], 0.0, side="right"))
    if q == 0:
        u, v = np.nonzero(mask)
        keep = u != v
        u = u[keep]
        v = v[keep]
        return shortest_path(
            sp.csr_matrix((D[u, v], (u, v)), shape=(M, M)),
            directed=False,
        )
    n_q = M - q
    if n_q <= 1:
        return np.zeros((M, M), dtype=np.float64)
    parent = np.arange(M + q, dtype=np.intp)
    for j in range(q - 1, -1, -1):
        root = parent[M + j]
        parent[int(link[j, 0])] = root
        parent[int(link[j, 1])] = root
    _, labels = np.unique(parent[:M], return_inverse=True)
    u, v = np.nonzero(mask)
    lu = labels[u]
    lv = labels[v]
    keep = lu != lv
    lu = lu[keep]
    lv = lv[keep]
    w = D[u[keep], v[keep]]
    Q = np.full((n_q, n_q), np.inf, dtype=np.float64)
    np.minimum.at(Q, (lu, lv), w)
    np.minimum(Q, Q.T, out=Q)
    qu, qv = np.nonzero(np.isfinite(Q))
    G_q = shortest_path(
        sp.csr_matrix((Q[qu, qv], (qu, qv)), shape=(n_q, n_q)),
        directed=False,
    )
    return G_q[np.ix_(labels, labels)]


def sparse_local_graph(
    D_mat: np.ndarray,
    K_mat: np.ndarray,
    adj_local: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the MST-augmented local tangent graph and compute intrinsic geodesic
    shortest-path distances D_geo (continuously uniting connected manifolds and
    disjoint-support temporal leaps without any hard metric switch).
    """
    M = D_mat.shape[0]
    mst_mask, _, mst_link = _spanning_face_basis(D_mat)
    if adj_local is not None:
        mask = adj_local | mst_mask
    else:
        mask = (K_mat >= (1.0 / max(M, 2))) & (~np.eye(M, dtype=bool))
        mask = mask | mst_mask
    edge_len = D_mat.copy()
    D_geo = _exact_geodesic_costs(edge_len, mask, mst_link)
    return mask, edge_len, D_geo


def _logsumexp_axis(A: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(A, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(A - m), axis=axis) + 1e-300)


def _solve_uot_slice(
    K_log: np.ndarray,
    log_a: np.ndarray,
    log_b: np.ndarray,
    lam_ub: float,
    tol: float = 1e-10,
    max_iter: int = 1000,
    m_hist: int = 6,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Active-support Chizat-stabilized, Anderson-accelerated Translation-Invariant unbalanced
    Sinkhorn (Sejourne, Vialard & Peyre 2022) solving the exact dual fixed point:
      u = lam_ub * (log_a - lse_row(K_log + v)),  v = lam_ub * (log_b - lse_col(K_log + u)).
    """
    na, nb = K_log.shape
    transposed = na > nb
    K, la, lb = (K_log.T, log_b, log_a) if transposed else (K_log, log_a, log_b)
    n, m = K.shape
    gamma = (1.0 - lam_ub) / max(lam_ub, 1e-15)

    au = np.zeros(n, dtype=np.float64)
    av = np.zeros(m, dtype=np.float64)
    ks = float(np.max(K))
    K_mat = np.exp(K - ks)
    n_abs = 0

    def _lse_mv(vec: np.ndarray, anchor: np.ndarray, other: np.ndarray, axis: int) -> np.ndarray:
        dv = vec - anchor
        if float(np.max(np.abs(dv))) < 250.0 and n_abs < 40:
            s = (K_mat.T @ np.exp(dv)) if axis == 0 else (K_mat @ np.exp(dv))
            if np.all(np.isfinite(s)) and float(np.min(s)) > 1e-250:
                return np.log(s) + ks - other
        return _logsumexp_axis(K + (vec[:, None] if axis == 0 else vec[None, :]), axis=axis)

    def _ti_step(u_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal au, av, ks, K_mat, n_abs
        v_out = lam_ub * (lb - _lse_mv(u_in, au, av, 0))
        if float(np.max(np.abs(v_out - av))) > 120.0 and n_abs < 40:
            L = K + u_in[:, None] + v_out[None, :]
            ks = float(np.max(L))
            au = u_in.copy()
            av = v_out.copy()
            K_mat = np.exp(L - ks)
            n_abs += 1
        u_out = lam_ub * (la - _lse_mv(v_out, av, au, 1))
        if gamma > 1e-10:
            c = (0.5 / gamma) * (
                float(_logsumexp_axis(la - gamma * u_out, 0))
                - float(_logsumexp_axis(lb - gamma * v_out, 0))
            )
            u_out = u_out + c
            v_out = v_out - c
        return u_out, v_out

    u = np.zeros(n, dtype=np.float64)
    gu, v = _ti_step(u)
    f = gu - u
    err = float(np.max(np.abs(f)))
    if err < tol:
        return (v, gu, True) if transposed else (gu, v, True)

    f_hist: list[np.ndarray] = []
    g_hist: list[np.ndarray] = []
    gu_prev, f_prev, err_prev = gu, f, err
    gu_safe = gu
    u = gu
    converged = False
    for it in range(2, max_iter + 1):
        gu, v = _ti_step(u)
        f = gu - u
        err = float(np.max(np.abs(f))) if np.all(np.isfinite(f)) else np.inf
        if err > 50.0 * max(err_prev, tol):
            f_hist.clear()
            g_hist.clear()
            gu, v = _ti_step(gu_safe)
            f = gu - gu_safe
            err = float(np.max(np.abs(f)))
            u = gu_safe
        if err < tol:
            v_chk = lam_ub * (lb - _lse_mv(gu, au, av, 0))
            if float(np.max(np.abs(v_chk - v))) < 10.0 * tol:
                v, converged = v_chk, True
                break
        f_hist = (f_hist + [f - f_prev])[-m_hist:]
        g_hist = (g_hist + [gu - gu_prev])[-m_hist:]
        gu_prev, f_prev, err_prev, gu_safe = gu, f, err, gu
        u_next = gu
        if it >= 3:
            Fm = np.column_stack(f_hist)
            FtF = Fm.T @ Fm
            reg = 1e-10 * (float(np.trace(FtF)) / len(f_hist) + 1e-30)
            try:
                u_aa = gu - np.column_stack(g_hist) @ np.linalg.solve(FtF + reg * np.eye(len(f_hist)), Fm.T @ f)
                if np.all(np.isfinite(u_aa)) and float(np.max(np.abs(u_aa - gu))) < 1e4 * max(err, 1.0):
                    u_next = u_aa
                else:
                    f_hist, g_hist = [], []
            except np.linalg.LinAlgError:
                f_hist, g_hist = [], []
        u = u_next
    return (v, gu, converged) if transposed else (gu, v, converged)


def solve_unbalanced_wfr_timecourse(
    rhos: np.ndarray,
    uniq_t: np.ndarray,
    D_ZZ: np.ndarray,
    K_sym: np.ndarray,
    mass: np.ndarray,
    eps_a: np.ndarray,
    d_global: float,
    omega_tilt: Optional[np.ndarray] = None,
) -> dict:
    """
    Active-support Anderson-accelerated TI-Sinkhorn Geodesic Entropic Unbalanced Transport
    across T >= 2 timepoints. Uses a single unified inter-slice manifold-geodesic ground cost
    C = D_wfr^2 and the mesh-invariant Liero-Mielke-Savare length scale delta_* = (1/pi)*sqrt(2*d/mu_1).
    """
    T, M = rhos.shape
    eps_bar = float(np.average(eps_a, weights=mass))
    mst_face, mst_max, mst_link = _spanning_face_basis(D_ZZ)
    eps_bridge = max(eps_bar, (mst_max ** 2) / (2.0 * (d_global + np.sqrt(2.0 * max(d_global, 1e-6)))))
    K_br = np.exp(-(D_ZZ ** 2) / (4.0 * eps_bridge))
    q_br = np.maximum(K_br @ mass, 1e-30)
    K1 = K_br / np.outer(q_br, q_br)
    P1 = K1 * mass[None, :]
    P1 /= np.maximum(P1.sum(axis=1, keepdims=True), 1e-30)
    pi1 = mass * (K1 * mass[None, :]).sum(axis=1)
    pi1 /= pi1.sum()
    sp1 = np.sqrt(pi1)
    S1 = (sp1[:, None] * P1) / (sp1[None, :] + 1e-30)
    S1 = 0.5 * (S1 + S1.T)
    if M > _DENSE_EIGH_MAX:
        try:
            v0_tr = np.ones(M, dtype=np.float64) / np.sqrt(float(M))
            ev1 = np.sort(eigsh(S1, k=4, which="LA", v0=v0_tr, maxiter=2000, return_eigenvectors=False))[::-1]
        except Exception:
            ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    else:
        ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    mu1_glob = max(float((1.0 - ev1[1]) / max(eps_bridge, 1e-12)) if len(ev1) > 1 else 1.0, 1e-6)
    delta_lms = float((1.0 / np.pi) * np.sqrt(2.0 * d_global / mu1_glob))

    # Unified inter-slice manifold-geodesic WFR ground cost C = D_wfr^2:
    # Local manifold edges preserve curved geodesic arms, while direct nearest-neighbor inter-slice
    # links between consecutive timepoints (t_k -> t_{k+1}) connect separated temporal islands symmetrically.
    adj_loc = K_sym >= np.exp(-2.0)
    np.fill_diagonal(adj_loc, False)
    adj_wfr = adj_loc.copy()
    for k in range(T - 1):
        src_m = np.where(rhos[k] > 1e-9)[0]
        dst_m = np.where(rhos[k + 1] > 1e-9)[0]
        if len(src_m) > 0 and len(dst_m) > 0:
            D_sd = D_ZZ[np.ix_(src_m, dst_m)]
            for ti, tj in (
                np.nonzero(D_sd == D_sd.min(axis=1, keepdims=True)),
                np.nonzero(D_sd == D_sd.min(axis=0, keepdims=True)),
            ):
                u_t = src_m[ti]
                v_t = dst_m[tj]
                adj_wfr[u_t, v_t] = True
                adj_wfr[v_t, u_t] = True
    adj_wfr = adj_wfr | mst_face
    D_wfr = _exact_geodesic_costs(D_ZZ, adj_wfr, mst_link)
    C_cost = D_wfr ** 2
    eps_ent = 2.0 * eps_bar
    tau_fr = delta_lms ** 2

    Pi_total = np.zeros((M, M), dtype=np.float64)
    Pi_list: list[np.ndarray] = []
    all_converged = True
    growth_num = np.zeros(M, dtype=np.float64)
    growth_den = np.zeros(M, dtype=np.float64)
    dts = np.maximum(np.diff(np.asarray(uniq_t, dtype=np.float64)), 1e-12)
    dt_med = float(np.median(dts)) if len(dts) > 0 else 1.0
    tilt_clipped = np.clip(0.5 * omega_tilt, -6.0, 6.0) if omega_tilt is not None else None
    for k in range(T - 1):
        dt = float(dts[k])
        eps_k = max(eps_ent * (dt / dt_med), 1e-12)
        lam_ub = tau_fr / (tau_fr + eps_k)
        max_a = float(np.max(rhos[k]))
        max_b = float(np.max(rhos[k + 1]))
        Pi_k = np.zeros((M, M), dtype=np.float64)
        if max_a > 0.0 and max_b > 0.0:
            act_a = np.where(rhos[k] > 1e-12 * max_a)[0]
            act_b = np.where(rhos[k + 1] > 1e-12 * max_b)[0]
            K_sub = -C_cost[np.ix_(act_a, act_b)] / eps_k
            if tilt_clipped is not None:
                K_sub = K_sub + tilt_clipped[np.ix_(act_a, act_b)]
            u_sub, v_sub, step_conv = _solve_uot_slice(
                K_sub, np.log(rhos[k, act_a]), np.log(rhos[k + 1, act_b]), lam_ub,
            )
            all_converged = all_converged and step_conv
            log_Pi_sub = K_sub + u_sub[:, None] + v_sub[None, :]
            Pi_sub = np.exp(log_Pi_sub - float(np.max(log_Pi_sub)))
            Pi_sub /= (float(Pi_sub.sum()) + 1e-30)
            Pi_k[np.ix_(act_a, act_b)] = Pi_sub
        Pi_list.append(Pi_k)
        Pi_total += Pi_k
        # Symmetric unbalanced WFR log-growth rate across outgoing t_k and incoming t_{k+1}
        # marginals so terminal-timepoint arms inherit pushforward growth.
        m_out = Pi_k.sum(axis=1)
        g_out = np.log((m_out + 1e-12) / (rhos[k] + 1e-12)) / dt
        growth_num += rhos[k] * g_out
        growth_den += rhos[k]
        # Terminal slice t_{T-1} has no outgoing transition; inherit exact WFR pushforward growth
        if k == T - 2:
            m_in = Pi_k.sum(axis=0)
            g_arr = (Pi_k.T @ g_out) / np.maximum(m_in, 1e-30)
            w_in = rhos[k + 1] * (m_in > 1e-12)
            growth_num += w_in * g_arr
            growth_den += w_in

    growth_lm = growth_num / np.maximum(growth_den, 1e-12)
    growth_lm -= np.average(growth_lm, weights=mass)

    J_wfr = Pi_total - Pi_total.T
    div_J = J_wfr.sum(axis=1)
    pi_floor = 1e-9 * float(np.max(Pi_total) + 1e-30)
    omega = np.log((Pi_total + pi_floor) / (Pi_total.T + pi_floor))
    t_mean_lm = (uniq_t[:, None] * rhos).sum(axis=0) / np.maximum(rhos.sum(axis=0), 1e-15)

    # Smooth transport kernel regularized by vanishing local diffusion on zero-outflow terminal states
    out_mass = Pi_total.sum(axis=1)
    P_loc = K_sym * mass[None, :]
    P_loc /= np.maximum(P_loc.sum(axis=1, keepdims=True), 1e-30)
    mean_out = float(np.mean(out_mass)) + 1e-30
    alpha_fwd = out_mass / (out_mass + mean_out * 1e-2)
    P_wfr_row = Pi_total / np.maximum(out_mass[:, None], 1e-30)
    P_fwd = alpha_fwd[:, None] * P_wfr_row + (1.0 - alpha_fwd[:, None]) * P_loc

    return {
        "Pi_total": Pi_total, "Pi_list": Pi_list, "J_wfr": J_wfr, "omega": omega,
        "growth_lm": growth_lm, "div_J": div_J, "t_mean_lm": t_mean_lm,
        "rhos": rhos, "uniq_t": uniq_t, "D_geo": D_wfr,
        "delta_lms": delta_lms, "eps_bridge": eps_bridge,
        "P_bridge": P1, "P_fwd": P_fwd, "converged": bool(all_converged),
    }


def find_timecourse_roots_and_sinks(
    rhos: np.ndarray,
    D_ZZ: np.ndarray,
    eps_a: np.ndarray,
    delta_lms: Optional[float] = None,
    adj_local: Optional[np.ndarray] = None,
    D_geo: Optional[np.ndarray] = None,
    P_smooth: Optional[np.ndarray] = None,
    slice_weights: Optional[np.ndarray] = None,
) -> tuple[list[int], list[int]]:
    """
    Spectral-scale 0-D Morse superlevel mode discovery at t_0 (roots) and t_{T-1} (sinks).
    Uses the component's canonical tangent graph and Coifman-Lafon diffusion smoother when
    supplied (falling back to a lazy self-looped local Gaussian kernel so degree-0 isolated
    landmarks are preserved) and the mesh-invariant length scale delta_* for mode separation.
    Candidate peaks are filtered against the dataset's empirical background cross-slice
    leakage floor via an exact Kish effective-sample-size two-sample log-likelihood ratio
    (Schwarz BIC) and opposite-endpoint dominance: time-reversal symmetric, invariant to
    slice-size imbalance, resistant to uniform or proportional label noise, and preserving
    living early-maturing terminal fates without hardcoded prominence cutoffs.
    """
    from .tpt import morse_superlevel_peaks

    M = D_ZZ.shape[0]
    T = rhos.shape[0]
    eye_m = np.eye(M, dtype=bool)
    if adj_local is None or P_smooth is None:
        eps_geom = np.sqrt(np.outer(eps_a, eps_a))
        K_loc = np.exp(-(D_ZZ ** 2) / (4.0 * np.maximum(eps_geom, 1e-12)))
        loc_keep = K_loc >= np.exp(-2.0)
    adj_t = (adj_local if adj_local is not None else loc_keep) & (~eye_m)
    if P_smooth is not None:
        P_sm = P_smooth
        n_smooth = 2
    else:
        # Keep diagonal (K_loc[i, i] = 1) so isolated degree-0 modes retain their density
        P_sm = np.where(loc_keep | eye_m, K_loc, 0.0)
        P_sm /= np.maximum(P_sm.sum(axis=1, keepdims=True), 1e-30)
        n_smooth = 4

    sep_spec = 0.5 * float(delta_lms) if (delta_lms is not None and delta_lms > 0.0) else 0.0
    if D_geo is not None:
        D_loc_graph = D_geo
    else:
        u_t, v_t = np.nonzero(adj_t)
        D_loc_graph = shortest_path(
            sp.csr_matrix((D_ZZ[u_t, v_t], (u_t, v_t)), shape=D_ZZ.shape),
            directed=False,
        )

    R_sm_T = np.asarray(rhos, dtype=np.float64).T.copy()
    for _ in range(n_smooth):
        R_sm_T = P_sm @ R_sm_T
    R_sm = R_sm_T.T

    if slice_weights is not None and len(slice_weights) == T and float(np.sum(slice_weights)) > 0.0:
        w = np.maximum(np.asarray(slice_weights, dtype=np.float64), 0.0)
    else:
        w = np.full(T, float(max(M, T)) / float(T), dtype=np.float64)
    N_tot = float(np.sum(w))

    m_t = w[:, None] * rhos
    m_all = np.sum(m_t, axis=0)
    m_sm = w[:, None] * R_sm
    m_all_sm = np.sum(m_sm, axis=0)
    max_r = np.max(R_sm, axis=0, keepdims=True)
    is_uniq = np.sum(R_sm == max_r, axis=0) == 1
    dom_slice = np.where(is_uniq, np.argmax(R_sm, axis=0), -1)

    def _kl_bernoulli(p: float, q: float) -> float:
        out = 0.0
        if p > 1e-15:
            out += p * float(np.log(p / max(q, 1e-15)))
        if p < 1.0 - 1e-15:
            out += (1.0 - p) * float(np.log((1.0 - p) / max(1.0 - q, 1e-15)))
        return out

    def _g2_excess(xa: float, na: float, xb: float, nb: float) -> float:
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        pa = min(max(xa / na, 0.0), 1.0)
        pb = min(max(xb / nb, 0.0), 1.0)
        if pa <= pb:
            return 0.0
        p_pool = (xa + xb) / (na + nb)
        return max(2.0 * (na * _kl_bernoulli(pa, p_pool) + nb * _kl_bernoulli(pb, p_pool)), 0.0)

    def _kish_neff(a: int) -> float:
        u = P_sm[a].copy()
        for _ in range(n_smooth - 1):
            u = u @ P_sm
        num = float(np.dot(u, m_all))
        den = float(np.dot(u * u, m_all))
        return (num * num) / max(den, 1e-30)

    def _bg_leakage(k_idx: int) -> tuple[float, float]:
        best_key: Optional[tuple[float, float]] = None
        best_pair = (0.0, max(N_tot, 1.0))
        for l_idx in range(T):
            if l_idx == k_idx:
                continue
            mask = dom_slice == l_idx
            if not np.any(mask):
                continue
            nl = float(np.sum(m_all[mask]))
            if nl <= 0.0:
                continue
            xl = float(np.sum(m_t[k_idx, mask]))
            # Uniform Beta(1, 1) Laplace posterior mean favors clean, well-populated slices
            key = ((xl + 1.0) / (nl + 2.0), -nl)
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (xl, nl)
        return best_pair

    def _find_modes(k_idx: int, opp_idx: int) -> list[int]:
        rho_sm = R_sm[k_idx]
        opp_sm = R_sm[opp_idx]
        xb, nb = _bg_leakage(k_idx)
        # Anscombe variance-stabilizing sqrt transform makes homoscedastic Nyquist peak testing
        # exact on unbalanced non-negative time-course densities.
        rho_sq = np.sqrt(np.maximum(rho_sm, 0.0))
        cand_peaks, _, _ = morse_superlevel_peaks(rho_sq, adj_t)
        mult_pen = 2.0 * float(np.log(max(len(cand_peaks) * max(T - 1, 1), 1)))
        modes = []
        for a in cand_peaks:
            if rho_sm[a] <= opp_sm[a]:
                continue
            na = _kish_neff(a)
            pa = float(m_sm[k_idx, a] / max(m_all_sm[a], 1e-30))
            if _g2_excess(na * pa, na, xb, nb) <= float(np.log(max(na + nb, np.e))) + mult_pen:
                continue
            if any(D_loc_graph[a, b] < max(sep_spec, 3.0 * np.sqrt(eps_a[a] + eps_a[b])) for b in modes):
                continue
            modes.append(a)
        return modes if modes else [int(np.argmax(rho_sm))]

    roots = _find_modes(0, T - 1)
    sinks = [
        s for s in _find_modes(T - 1, 0)
        if all(D_loc_graph[s, r] >= max(sep_spec, 3.0 * np.sqrt(eps_a[s] + eps_a[r])) for r in roots)
    ]
    if not sinks:
        sinks = [int(np.argmax(np.min(D_ZZ[:, roots], axis=1) * rhos[-1]))]
    return roots, sinks


def solve_hodge_potential(
    omega_ext: np.ndarray,
    edge_mask: np.ndarray,
    edge_len: np.ndarray,
    eps_c: np.ndarray,
) -> np.ndarray:
    """
    Minimum-norm W_e-weighted Hodge gradient potential phi minimizing
      sum_e ell_e^{-2} (phi_v - phi_u - alpha_uv)^2,
    where alpha_uv = 2 * sqrt(eps_g) * omega_uv recovers the pullback tangent 1-form.
    """
    Mc = len(eps_c)
    u, v = np.where(np.triu(edge_mask, k=1))
    if len(u) == 0:
        return np.zeros(Mc, dtype=np.float64)
    eps_g = np.sqrt(np.maximum(eps_c[u] * eps_c[v], 1e-24))
    alpha = omega_ext[u, v] * (2.0 * np.sqrt(eps_g))
    w_e = 1.0 / np.maximum(edge_len[u, v] ** 2, 1e-12)
    n_e = len(u)
    rows = np.concatenate([np.arange(n_e), np.arange(n_e)])
    cols = np.concatenate([u, v])
    vals = np.concatenate([-np.ones(n_e), np.ones(n_e)])
    B_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n_e, Mc))
    L_h = (B_sp.T @ sp.diags(w_e) @ B_sp).tolil()
    rhs = B_sp.T @ (w_e * alpha)
    L_h[0, :] = 0.0
    L_h[0, 0] = 1.0
    rhs[0] = 0.0
    phi = spsolve(L_h.tocsr() + 1e-10 * sp.eye(Mc, format="csr"), rhs)
    return phi - float(np.min(phi))


def _haar_or_quad_pvalue(a_mat: np.ndarray, r: int) -> float:
    """Exact Haar-O(r) upper tail for the PSD quadratic form E(Q) = sum_j (tr(A_j Q))^2."""
    a_scale = float(np.max(np.abs(a_mat)))
    if a_scale <= 0.0 or not np.isfinite(a_scale):
        return 1.0
    a_s = a_mat / a_scale
    k_tot = a_s.shape[0]
    a_ten = a_s.reshape(k_tot, r, r)
    tr_all = np.einsum("jaa->j", a_ten)
    obs = float(np.dot(tr_all, tr_all))

    if r == 2:
        s_mat = 0.5 * (a_s.T @ a_s + (a_s.T @ a_s).T)
        basis_pairs = (
            (np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.0, -1.0, 1.0, 0.0])),
            (np.array([1.0, 0.0, 0.0, -1.0]), np.array([0.0, 1.0, 1.0, 0.0])),
        )
        p_sum = 0.0
        for u1, u2 in basis_pairs:
            a11 = float(u1 @ (s_mat @ u1))
            a22 = float(u2 @ (s_mat @ u2))
            a12 = float(u1 @ (s_mat @ u2))
            mid = 0.5 * (a11 + a22)
            amp = float(np.hypot(0.5 * (a11 - a22), a12))
            if amp <= 1e-14 * max(abs(mid), 1e-30):
                p_sum += 1.0 if mid >= obs - 1e-14 * max(abs(obs), 1e-30) else 0.0
            else:
                p_sum += float(np.arccos(np.clip((obs - mid) / amp, -1.0, 1.0)) / np.pi)
        return 0.5 * p_sum

    tr_s = float(np.sum(a_s * a_s))
    mean = tr_s / float(r)
    if mean <= 0.0 or not np.isfinite(mean):
        return 1.0
    m_col = np.einsum("jab,jcb->ac", a_ten, a_ten)
    m_row = np.einsum("jab,jad->bd", a_ten, a_ten)
    c12 = float(np.sum(m_row * m_row))
    c21 = float(np.sum(m_col * m_col))
    if r <= 32:
        s_mat = a_s.T @ a_s
        t_ten = s_mat.reshape(r, r, r, r)
        c22 = float(np.sum(s_mat * s_mat))
        c23 = float(np.sum(t_ten * t_ten.transpose(0, 3, 2, 1)))
    else:
        g_a = a_s @ a_s.T
        c22 = float(np.sum(g_a * g_a))
        c23 = 0.0
        # Exact streaming contraction avoiding O(r^4) tensor when r > 32
        for j in range(k_tot):
            prod = np.einsum("ab,kad->kbd", a_ten[j], a_ten)
            c23 += float(np.sum(prod * prod.transpose(0, 2, 1)))
    denom = float(r * (r - 1) * (r + 2))
    e2 = ((r + 1) * (tr_s * tr_s + 2.0 * c22) - 2.0 * (c12 + c21 + c23)) / denom
    var = max(0.0, e2 - mean * mean)
    if var <= 1e-24 * max(mean * mean, 1e-30):
        return 1.0 if obs <= mean else 0.0
    p_val = float(_sp_gamma.sf(obs, (mean * mean) / var, scale=var / mean))
    return p_val if np.isfinite(p_val) else 1.0


def _haar_or_hodge_pvalue(
    Zc: np.ndarray,
    v_unit: np.ndarray,
    C: np.ndarray,
    psi_p: np.ndarray,
    mu_p: np.ndarray,
    h1_cocycles: Optional[list[dict]] = None,
) -> tuple[float, float]:
    """
    Exact deterministic Haar-O(r) rotational alignment test for the pullback 1-form
    alpha(Qv)_ab = 0.5 * (z_b - z_a) . Q(v_a + v_b) under the isotropic smoothed-noise
    null V = S xi (xi ~ N(0, sigma^2 I), invariant in distribution under Q in O(r) for
    any scalar spatial smoother S).

    Evaluates both closed-form Coifman-Lafon Sobolev norms of the same null — local
    Dirichlet energy (1 / sqrt(mu_j) mode weights, capturing multi-lineage radial and
    curved flows) and global potential variance Var_pi(phi) (1 / mu_j mode weights,
    capturing global drift along thick bands and curved sheets) — combined via exact
    Bonferroni p_rot = min(1, 2 * min(p_dir, p_pot)).
    """
    Mc, r = Zc.shape
    u_e, v_e = np.where(np.triu(C > 1e-12 * max(float(np.max(C)), 1e-30), k=1))
    if len(u_e) == 0 or len(mu_p) == 0:
        return 1.0, 1.0
    c_e = C[u_e, v_e]
    dz = Zc[v_e] - Zc[u_e]
    v_mid = 0.5 * (v_unit[u_e] + v_unit[v_e])
    alpha_obs = np.sum(dz * v_mid, axis=1)
    et_c_obs = float(np.sum(c_e * alpha_obs * alpha_obs))
    if et_c_obs <= 0.0 or not np.isfinite(et_c_obs):
        return 1.0, 0.0
    if r < 2:
        div_obs = np.zeros(Mc, dtype=np.float64)
        np.add.at(div_obs, v_e, c_e * alpha_obs)
        np.add.at(div_obs, u_e, -c_e * alpha_obs)
        e_ex = float(np.sum(((psi_p.T @ div_obs) ** 2) / mu_p))
        return 1.0, min(1.0, e_ex / et_c_obs)

    d_c = C.sum(axis=1)
    t_a = d_c[:, None] * Zc - (C @ Zc)
    cv = C @ v_unit
    inv_sm = 1.0 / np.sqrt(mu_p)
    kp = len(mu_p)
    a_dir_cols = [
        (psi_p.T @ (0.5 * (v_unit * t_a[:, q : q + 1] + cv * Zc[:, q : q + 1] - C @ (v_unit * Zc[:, q : q + 1]))))
        * inv_sm[:, None]
        for q in range(r)
    ]
    a_dir = np.stack(a_dir_cols, axis=2).reshape(kp, r * r)
    tr_a = np.einsum("jaa->j", a_dir.reshape(kp, r, r))
    ex_obs = float(np.dot(tr_a, tr_a)) / et_c_obs
    a_pot = a_dir * inv_sm[:, None]
    hm_obs = 0.0

    # Combine exact and persistent H^1 harmonic modes normalized by their Haar-expected scale
    harm_rows: list[np.ndarray] = []
    if h1_cocycles:
        et_c_q = float(np.sum(c_e * np.sum(dz * dz, axis=1) * np.sum(v_mid * v_mid, axis=1))) / float(r)
        if et_c_q > 0.0 and np.isfinite(et_c_q):
            a_dir = a_dir / np.sqrt(et_c_q)
            a_pot = a_pot / np.sqrt(et_c_q / max(float(mu_p[0]), 1e-12))
            for coc in h1_cocycles:
                eu, ev_, sub_i, eta, we_c = coc["edges_u"], coc["edges_v"], coc["sub_idx"], coc["eta_e"], coc["w_e"]
                if len(eu) == 0:
                    continue
                dz_k = Zc[sub_i[ev_]] - Zc[sub_i[eu]]
                vm_k = 0.5 * (v_unit[sub_i[eu]] + v_unit[sub_i[ev_]])
                eta2 = float(np.sum(we_c * eta * eta))
                et_k_obs = float(np.sum(we_c * (np.sum(dz_k * vm_k, axis=1) ** 2)))
                et_k_q = float(np.sum(we_c * np.sum(dz_k * dz_k, axis=1) * np.sum(vm_k * vm_k, axis=1))) / float(r)
                if eta2 > 0.0 and et_k_obs > 0.0 and et_k_q > 0.0:
                    ah = ((vm_k * (we_c * eta)[:, None]).T @ dz_k) / np.sqrt(eta2)
                    hm_obs = max(hm_obs, (float(np.trace(ah)) ** 2) / et_k_obs)
                    harm_rows.append(ah.reshape(-1) / np.sqrt(et_k_q))
    if harm_rows:
        h_blk = np.vstack(harm_rows)
        a_dir = np.vstack([a_dir, h_blk])
        a_pot = np.vstack([a_pot, h_blk])
    ex_harm = min(1.0, ex_obs + hm_obs)

    p_dir = _haar_or_quad_pvalue(a_dir, r)
    p_pot = _haar_or_quad_pvalue(a_pot, r)
    return min(1.0, 2.0 * min(p_dir, p_pot)), ex_harm


def calibrate_velocity_prior(
    Zc: np.ndarray,
    vel_lm: np.ndarray,
    vel_den_cells: np.ndarray,
    argmax_lm_cells: np.ndarray,
    lm_c: np.ndarray,
    Kc: np.ndarray,
    eps_c: np.ndarray,
    omega_time: Optional[np.ndarray] = None,
    edge_weight: Optional[np.ndarray] = None,
    op_one: Optional[dict] = None,
    eps_bar: Optional[float] = None,
    h1_cocycles: Optional[list[dict]] = None,
    vel_raw_lm: Optional[np.ndarray] = None,
    vel_par_lm: Optional[np.ndarray] = None,
    vel_raw_gram: Optional[np.ndarray] = None,
    v_subspace: Optional[np.ndarray] = None,
    n_comps: int = 1,
) -> tuple[np.ndarray, float]:
    """
    Dimensionless, scale-invariant tangent-projected 1-form for an external velocity prior:
      omega_vel(i, j) = (z_j - z_i) . (v_hat_i + v_hat_j) / (4 * sqrt(eps_g)),
    with v_hat = v / sqrt(mean(||v||^2)), strictly invariant to positive rescaling c * V.

    Calibrated against the isotropic locally-smoothed noise null V = S xi (covering white
    noise, kNN-smoothed noise for arbitrary k, and Gaussian/diffusion-smoothed noise) via
    three exact scale-, shift-, rotation-, and permutation-invariant factors:
      1. Within-landmark empirical-Bayes SNR shrinkage w_snr (eliminates i.i.d. white noise).
      2. Ambient-to-signal-subspace F-test shrinkage w_sub when D > r with Satterthwaite
         spatial effective degrees of freedom (eliminates ambient-isotropic noise for any k).
      3. Intrinsic Haar-O(r) Bonferroni-combined Dirichlet + potential-variance rotational alignment
         (exact O(2) tail / Collins-Sniady Weingarten calculus) with continuous quadratic
         Stein shrinkage max(0, 1 - (p_rot / alpha_k)^2) at alpha_k = 0.05 / n_comps,
         weighted by exact+harmonic 1-form purity.
    When temporal transport omega_time is present, also multiplied by flux-weighted positive
    cosine alignment max(0, cos_W(omega_vel, omega_time))^2.
    """
    Mc = Zc.shape[0]
    zeros = np.zeros((Mc, Mc), dtype=np.float64)
    v_lm = np.asarray(vel_lm, dtype=np.float64)
    max_lm = float(np.max(np.abs(v_lm))) if (v_lm.size > 0 and np.all(np.isfinite(v_lm))) else 0.0
    if max_lm <= 0.0:
        return zeros, 0.0

    # 1. Within-landmark empirical-Bayes SNR shrinkage strictly on cells inside this component
    lm_map = {int(g): idx for idx, g in enumerate(lm_c)}
    valid_cells = np.array([int(g) in lm_map for g in argmax_lm_cells], dtype=bool)
    if int(valid_cells.sum()) < 2:
        return zeros, 0.0
    local_ids = np.array([lm_map[int(g)] for g in argmax_lm_cells[valid_cells]], dtype=int)
    v_sub = np.asarray(vel_den_cells[valid_cells], dtype=np.float64)
    if not np.all(np.isfinite(v_sub)):
        return zeros, 0.0
    v_scale = max(float(np.max(np.abs(v_sub))), max_lm)
    v_sub_s = v_sub / v_scale
    v_lm_s = v_lm / v_scale
    sig_var = float(np.mean(np.sum(v_lm_s ** 2, axis=1)))
    resid_var = float(np.mean(np.sum((v_sub_s - v_lm_s[local_ids]) ** 2, axis=1)))
    n_eff = max(1.0, float(len(v_sub_s)) / max(Mc, 1))
    w_snr = float(max(0.0, 1.0 - (resid_var / n_eff) / sig_var)) if (sig_var > 0.0 and np.isfinite(sig_var)) else 0.0
    if w_snr <= 0.0:
        return zeros, 0.0

    alpha_k = 0.05 / max(1, int(n_comps))
    w_sub = 1.0
    w_coh = 1.0
    r_dim = Zc.shape[1]

    if op_one is not None and Mc >= 3:
        P_c = op_one["P"]
        pi_c = op_one["pi"]
        psi_c = op_one["psi"]
        mu_c = op_one["mu"]

        # 2. Ambient-to-signal-subspace F-test shrinkage when D > r
        if v_subspace is not None and v_subspace.shape[0] > v_subspace.shape[1]:
            d_amb, r_sub = int(v_subspace.shape[0]), int(v_subspace.shape[1])
            e_all = 0.0
            e_par = 0.0
            aj_r2 = None
            if vel_raw_lm is not None and np.all(np.isfinite(vel_raw_lm)):
                rm = float(np.max(np.abs(vel_raw_lm)))
                if rm > 0.0:
                    vr_c = np.asarray(vel_raw_lm, dtype=np.float64) / rm
                    e_all = float(np.sum(pi_c[:, None] * (vr_c * vr_c)))
                    if e_all > 0.0:
                        v_par = vr_c @ v_subspace
                        e_par = float(np.sum(pi_c[:, None] * (v_par * v_par)))
                        aj_r = psi_c.T @ (pi_c[:, None] * (vr_c / np.sqrt(e_all)))
                        aj_r2 = np.sum(aj_r * aj_r, axis=1)
            elif vel_raw_gram is not None and vel_par_lm is not None:
                gm = float(np.max(np.abs(vel_raw_gram)))
                if gm > 0.0 and np.all(np.isfinite(vel_raw_gram)) and np.all(np.isfinite(vel_par_lm)):
                    g_s = vel_raw_gram / gm
                    vp_s = vel_par_lm / np.sqrt(gm)
                    e_all = float(np.dot(pi_c, np.diag(g_s)))
                    if e_all > 0.0:
                        e_par = float(np.sum(pi_c[:, None] * (vp_s * vp_s)))
                        w_psi = pi_c[:, None] * psi_c
                        aj_r2 = np.maximum(np.sum(w_psi * (g_s @ w_psi), axis=0), 0.0) / e_all
            if e_all > 0.0 and aj_r2 is not None:
                e_perp = max(e_all - e_par, 0.0)
                if e_perp > 0.0:
                    f_sub = (e_par / float(r_sub)) / (e_perp / float(d_amb - r_sub))
                    rem_r = max(0.0, 1.0 - float(np.sum(aj_r2)))
                    n_tail = max(Mc - len(aj_r2), 1)
                    denom_m = float(np.sum(aj_r2 * aj_r2)) + (rem_r * rem_r) / float(n_tail)
                    m_eff = float(np.clip(((float(d_amb) + 2.0) / float(d_amb)) / max(denom_m, 1e-30), 1.0, float(Mc)))
                    f_crit = float(_sp_f.isf(alpha_k, float(r_sub) * m_eff, float(d_amb - r_sub) * m_eff))
                    w_sub = float(max(0.0, 1.0 - f_crit / f_sub)) if (f_sub > 0.0 and np.isfinite(f_crit)) else 0.0
        if w_sub <= 0.0:
            return zeros, 0.0

        # 3. Intrinsic Haar-O(r) global Hodge-Helmholtz rotational alignment (continuous Stein shrinkage)
        e_soft = float(np.sum(pi_c[:, None] * (v_lm_s * v_lm_s)))
        if e_soft <= 0.0:
            return zeros, 0.0
        v_unit = v_lm_s / np.sqrt(e_soft)
        eb = float(eps_bar) if (eps_bar is not None and eps_bar > 0.0) else float(np.median(eps_c))
        c_mat = (pi_c[:, None] * P_c) / max(eb, 1e-12)
        c_mat = 0.5 * (c_mat + c_mat.T)
        np.fill_diagonal(c_mat, 0.0)
        pos_m = mu_c > 1e-10 * max(float(np.max(mu_c)), 1e-30)
        p_rot, ex_harm = _haar_or_hodge_pvalue(Zc, v_unit, c_mat, psi_c[:, pos_m], mu_c[pos_m], h1_cocycles)
        if r_dim < 2:
            # No non-trivial rotation group in 1-D; embedded r=1 relies on ambient F-test w_sub.
            has_amb = (v_subspace is not None and v_subspace.shape[0] > v_subspace.shape[1])
            w_coh = ex_harm if has_amb else 0.0
        else:
            # Continuous quadratic Stein shrinkage matching the O(2) energy-gap law 1 - cos(pi*p) ~ (pi*p)^2/2
            w_rot = float(max(0.0, 1.0 - (p_rot / max(alpha_k, 1e-30)) ** 2))
            w_coh = w_rot * ex_harm

    w_base = w_snr * w_sub * w_coh
    if w_base <= 0.0:
        return zeros, 0.0

    # Underflow/overflow-safe RMS-normalized dimensionless tangent 1-form via 2 BLAS GEMMs
    v_lm_u = v_lm / max_lm
    v_hat = v_lm_u / float(np.sqrt(np.mean(np.sum(v_lm_u ** 2, axis=1))))
    zv_diag = np.sum(Zc * v_hat, axis=1)
    proj_ij = 0.5 * ((v_hat @ Zc.T) - (Zc @ v_hat.T) + zv_diag[None, :] - zv_diag[:, None])
    eps_g = np.sqrt(np.outer(eps_c, eps_c))
    omega_vel = proj_ij / (2.0 * np.sqrt(np.maximum(eps_g, 1e-12)))
    omega_vel = 0.5 * (omega_vel - omega_vel.T)

    if omega_time is not None:
        off = ~np.eye(Mc, dtype=bool)
        a = np.asarray(omega_vel[off], dtype=np.float64)
        b = np.asarray(omega_time[off], dtype=np.float64)
        if a.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return zeros, 0.0
        if edge_weight is not None:
            ew = np.asarray(edge_weight[off], dtype=np.float64)
        else:
            ew = np.maximum(np.asarray(Kc[off], dtype=np.float64), 0.0)
        max_w = float(np.max(ew)) if np.all(np.isfinite(ew)) else 0.0
        max_a = float(np.max(np.abs(a)))
        max_b = float(np.max(np.abs(b)))
        if max_a <= 0.0 or max_b <= 0.0 or max_w <= 0.0:
            return zeros, 0.0
        a_s = a / max_a
        b_s = b / max_b
        w_s = np.maximum(ew, 0.0) / max_w
        na2 = float(np.sum(w_s * a_s * a_s))
        nb2 = float(np.sum(w_s * b_s * b_s))
        if na2 <= 0.0 or nb2 <= 0.0:
            return zeros, 0.0
        cos_agree = float(np.clip(np.sum(w_s * a_s * b_s) / np.sqrt(na2 * nb2), -1.0, 1.0))
        w = w_base * (max(0.0, cos_agree))
        return w * omega_vel, float(w)

    return w_base * omega_vel, float(w_base)
