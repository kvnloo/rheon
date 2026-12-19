"""
Geodesic Entropic Unbalanced Transport (WFR / Schrodinger Bridge) and
Velocity Prior Calibration for Rheon v0.6.0.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.sparse.linalg import eigsh, spsolve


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
    mst = minimum_spanning_tree(D_mat).toarray()
    mst_mask = (mst + mst.T) > 0
    if adj_local is not None:
        mask = adj_local | mst_mask
    else:
        mask = (K_mat >= (1.0 / max(M, 2))) & (~np.eye(M, dtype=bool))
        mask = mask | mst_mask
    edge_len = D_mat.copy()
    D_geo = shortest_path(sp.csr_matrix(np.where(mask, edge_len, 0.0)), directed=False)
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
    K_mat = np.exp(np.clip(K - ks, -745.0, 0.0))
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
            K_mat = np.exp(np.clip(L - ks, -745.0, 0.0))
            n_abs += 1
        u_out = lam_ub * (la - _lse_mv(v_out, av, au, 1))
        if gamma > 1e-15:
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
    adj_local: Optional[np.ndarray] = None,
    omega_tilt: Optional[np.ndarray] = None,
) -> dict:
    """
    Chizat-stabilized BLAS + exact log-domain fallback Geodesic Entropic Unbalanced Transport
    across T >= 2 timepoints. Uses a single unified inter-slice manifold-geodesic ground cost
    C = D_wfr^2 and the mesh-invariant Liero-Mielke-Savare length scale delta_* = (1/pi)*sqrt(2*d/mu_1).
    """
    T, M = rhos.shape
    eps_bar = float(np.average(eps_a, weights=mass))
    mst_max = float(minimum_spanning_tree(D_ZZ).max())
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
    if M > 300:
        try:
            v0_tr = np.ones(M, dtype=np.float64) / np.sqrt(float(M))
            ev1 = np.sort(eigsh(S1, k=4, which="LA", v0=v0_tr, maxiter=2000, return_eigenvectors=False))[::-1]
        except Exception:
            ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    else:
        ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    mu1_glob = max(float((1.0 - ev1[1]) / max(eps_bridge, 1e-12)) if len(ev1) > 1 else 1.0, 1e-6)
    delta_lms = float((1.0 / np.pi) * np.sqrt(2.0 * d_global / mu1_glob))

    # Unified inter-slice manifold-geodesic WFR ground cost C = D_wfr^2 (zero is_disjoint cliff!):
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
            for idx_i, a in enumerate(src_m):
                b = int(dst_m[int(np.argmin(D_sd[idx_i]))])
                adj_wfr[a, b] = adj_wfr[b, a] = True
            for idx_j, b in enumerate(dst_m):
                a = int(src_m[int(np.argmin(D_sd[:, idx_j]))])
                adj_wfr[a, b] = adj_wfr[b, a] = True
    mst_wfr = minimum_spanning_tree(D_ZZ).toarray() > 0
    adj_wfr = adj_wfr | mst_wfr | mst_wfr.T
    D_wfr = shortest_path(sp.csr_matrix(np.where(adj_wfr, D_ZZ, 0.0)), directed=False)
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
        # Exact symmetric unbalanced WFR log-growth rate across BOTH outgoing t_k and incoming t_{k+1}
        # marginals (so final-timepoint proliferating/apoptotic arms receive exact WFR growth instead of 0!)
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
) -> tuple[list[int], list[int]]:
    """
    Spectral-scale 0-D Morse superlevel mode discovery at t_0 (roots) and t_{T-1} (sinks).
    Uses the component's canonical tangent graph and Coifman-Lafon diffusion smoother when
    supplied (falling back to a lazy self-looped local Gaussian kernel so degree-0 isolated
    landmarks are preserved) and the mesh-invariant length scale delta_* for mode separation.
    """
    from .tpt import morse_superlevel_peaks

    M = D_ZZ.shape[0]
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
    D_loc_graph = D_geo if D_geo is not None else shortest_path(sp.csr_matrix(np.where(adj_t, D_ZZ, 0.0)), directed=False)

    def _find_modes(rho_vec: np.ndarray) -> list[int]:
        rho_sm = rho_vec.copy()
        for _ in range(n_smooth):
            rho_sm = P_sm @ rho_sm
        cand_peaks, prom_r, _ = morse_superlevel_peaks(rho_sm, adj_t, rel_prom_min=0.25)
        rho_max = float(np.max(rho_sm)) + 1e-30
        modes = []
        for a in cand_peaks:
            if prom_r[a] < 0.05 * rho_max:
                continue
            if any(D_loc_graph[a, b] < max(sep_spec, 3.0 * np.sqrt(eps_a[a] + eps_a[b])) for b in modes):
                continue
            modes.append(a)
        return modes if modes else [int(np.argmax(rho_sm))]

    roots = _find_modes(rhos[0])
    sinks = [s for s in _find_modes(rhos[-1]) if all(D_loc_graph[s, r] >= max(sep_spec, 3.0 * np.sqrt(eps_a[s] + eps_a[r])) for r in roots)]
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
) -> tuple[np.ndarray, float]:
    """
    Dimensionless, scale-invariant tangent-projected 1-form for an external velocity prior:
      omega_vel(i, j) = (z_j - z_i) . (v_hat_i + v_hat_j) / (4 * sqrt(eps_g)),
    with v_hat = v / sqrt(mean(||v||^2)), strictly invariant to positive rescaling c * V.
    Calibrated by within-landmark empirical-Bayes SNR shrinkage max(0, 1 - sigma_within^2 / (n_eff * sigma_total^2)),
    and (when temporal transport omega_time is present) multiplied by flux-weighted positive
    cosine alignment max(0, cos_W(omega_vel, omega_time))^2.
    """
    Mc = Zc.shape[0]
    zeros = np.zeros((Mc, Mc), dtype=np.float64)
    v_lm = np.asarray(vel_lm, dtype=np.float64)
    max_lm = float(np.max(np.abs(v_lm))) if (v_lm.size > 0 and np.all(np.isfinite(v_lm))) else 0.0
    if max_lm <= 0.0:
        return zeros, 0.0

    # Within-landmark empirical-Bayes SNR shrinkage strictly on cells assigned inside this component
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

    # Underflow/overflow-safe RMS-normalized dimensionless tangent 1-form via 2 BLAS GEMMs
    v_lm_u = v_lm / max_lm
    v_hat = v_lm_u / float(np.sqrt(np.mean(np.sum(v_lm_u ** 2, axis=1))))
    zv_diag = np.sum(Zc * v_hat, axis=1)
    proj_ij = 0.5 * ((v_hat @ Zc.T) - (Zc @ v_hat.T) + zv_diag[None, :] - zv_diag[:, None])
    eps_g = np.sqrt(np.outer(eps_c, eps_c))
    omega_vel = proj_ij / (2.0 * np.sqrt(np.maximum(eps_g, 1e-12)))
    omega_vel = 0.5 * (omega_vel - omega_vel.T)

    if omega_time is not None:
        mask = (Kc > 1e-4) & (~np.eye(Mc, dtype=bool))
        a = np.asarray(omega_vel[mask], dtype=np.float64)
        b = np.asarray(omega_time[mask], dtype=np.float64)
        if a.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return zeros, 0.0
        ew = np.asarray(edge_weight[mask], dtype=np.float64) if edge_weight is not None else np.ones_like(a)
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
        w = w_snr * (max(0.0, cos_agree) ** 2)
        return w * omega_vel, float(w)

    return w_snr * omega_vel, w_snr
