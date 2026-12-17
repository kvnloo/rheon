"""
Neumann Heat-Kernel Reflection & 0-D Morse Persistence Tip Discovery,
2-Step Smoothed Coifman-Lafon Diffusion-Tensor Unrooted Origin,
Exact Doob h-Transform & Finite-Time TPT Committors,
and Crane Heat-Method Hodge Arc-Length Pseudotime for Rheon v0.6.0.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, splu
from scipy.stats import norm as _sp_norm, spearmanr as _spearmanr


def morse_superlevel_peaks(
    f: np.ndarray,
    adj: np.ndarray,
    rel_prom_min: float = 0.25,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """
    Exact 0-D Morse superlevel persistence (Elder-Rule Union-Find) on a graph.
    Returns (significant_peaks, prominence_per_node, steepest_ascent_peak_basin).
    """
    Mc = len(f)
    if Mc == 0:
        return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=int)
    min_f = float(np.min(f))

    order_desc = np.argsort(-f)
    parent = np.full(Mc, -1, dtype=int)
    peak_of = np.arange(Mc, dtype=int)
    prominence = np.zeros(Mc, dtype=np.float64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in order_desc:
        u = int(u)
        nbrs = np.where(adj[u])[0]
        active_roots = []
        for nb in nbrs:
            nb = int(nb)
            if parent[nb] != -1:
                r = _find(nb)
                if r not in active_roots:
                    active_roots.append(r)
        if not active_roots:
            parent[u] = u
            peak_of[u] = u
            prominence[u] = float(f[u] - min_f)
        else:
            active_roots.sort(key=lambda r: -float(f[peak_of[r]]))
            elder = active_roots[0]
            parent[u] = elder
            for r in active_roots[1:]:
                p_die = int(peak_of[r])
                prominence[p_die] = float(f[p_die] - f[u])
                parent[r] = elder

    # Steepest-ascent Morse basin per landmark
    nxt = np.arange(Mc, dtype=int)
    for a in range(Mc):
        nb = np.where(adj[a])[0]
        if len(nb) > 0:
            bn = int(nb[int(np.argmax(f[nb]))])
            if f[bn] > f[a]:
                nxt[a] = bn
    basin = np.arange(Mc, dtype=int)
    for _ in range(Mc):
        nb = nxt[basin]
        if np.array_equal(nb, basin):
            break
        basin = nb

    peaks = []
    for a in order_desc:
        a = int(a)
        if prominence[a] <= 0.0:
            continue
        rel_prom = prominence[a] / max(float(f[a] - min_f), 1e-12)
        if rel_prom < rel_prom_min:
            continue
        peaks.append(a)
    if not peaks:
        peaks = [int(order_desc[0])]
    return peaks, prominence, basin


def diffusion_tensor_origin(P1: np.ndarray, Z_c: np.ndarray) -> tuple[int, np.ndarray]:
    """
    2-step smoothed Coifman-Lafon diffusion metric tensor rank:
      Gamma(z, z)_a = sum_b P1_{ab} (z_b - mu_a)(z_b - mu_a)^T,
      d_eff(a) = exp(H_vN(Gamma_a)), smoothed by 2 steps P1 @ (P1 @ d_eff).
    Uncommitted multipotent progenitors diffuse locally across the highest effective
    dimensionality; committed terminal tips are quasi-1D.
    """
    Mc = P1.shape[0]
    mu_t = P1 @ Z_c
    d_eff = np.ones(Mc, dtype=np.float64)
    for a in range(Mc):
        pa = P1[a]
        cov_a = (Z_c.T * pa) @ Z_c - np.outer(mu_t[a], mu_t[a])
        ev_a = np.maximum(np.linalg.eigvalsh(cov_a), 0.0)
        s_a = float(ev_a.sum())
        if s_a > 1e-12:
            p_a = ev_a / s_a
            d_eff[a] = np.exp(-float(np.sum(p_a * np.log(np.maximum(p_a, 1e-12)))))
    d_eff_sm = P1 @ (P1 @ d_eff)
    return int(np.argmax(d_eff_sm)), d_eff_sm


def discover_tips_and_origin(
    op_one: dict,
    D_geo: np.ndarray,
    K_c: np.ndarray,
    Z_c: np.ndarray,
    eps_c: np.ndarray,
    has_cycle: bool,
    cycle_core_mask: np.ndarray,
    adj_local: Optional[np.ndarray] = None,
) -> dict:
    """
    1. Neumann heat-kernel return diagonal p_{1/mu_2}(z, z) tip isolation via exact 0-D Morse
       superlevel persistence (Elder-Rule Union-Find; zero spherical-shell veto or diameter NMS).
    2. 2-step smoothed Coifman-Lafon diffusion-tensor rank unrooted origin discovery.
    """
    P1 = op_one["P"]
    Mc = P1.shape[0]
    psi = op_one["psi"]
    mu = op_one["mu"]

    # Heat-kernel return diagonal p_{t_2}(z, z) at 2nd-mode relaxation time t_2 = 1 / mu_2
    mu1 = max(float(mu[1]) if len(mu) > 1 else 1.0, 1e-12)
    mu2 = max(float(mu[2]) if len(mu) > 2 else mu1, 1e-12)
    mu_pos = np.maximum(mu[1:], 1e-12)
    g_weights = np.exp(-mu_pos / mu2)
    h_raw = (psi[:, 1:] ** 2) @ g_weights
    h_refl = P1 @ (P1 @ h_raw)

    tensor_origin, d_eff_sm = diffusion_tensor_origin(P1, Z_c)

    if adj_local is not None:
        adj = adj_local.copy()
        np.fill_diagonal(adj, False)
    else:
        adj = (K_c >= (1.0 / max(Mc, 2))) & (~np.eye(Mc, dtype=bool))
    for a in range(Mc):
        if adj[a].sum() < 2:
            nn = np.argsort(D_geo[a])[1 : min(4, Mc)]
            adj[a, nn] = True
            adj[nn, a] = True

    cand_peaks, prominence, tip_basin = morse_superlevel_peaks(h_refl, adj, rel_prom_min=0.25)

    # Filter out peaks inside an active cyclic core and merge peaks within 3 local diffusion lengths
    tips = []
    for a in cand_peaks:
        if has_cycle and cycle_core_mask[a]:
            continue
        if any(D_geo[a, prev_a] < 3.0 * np.sqrt(eps_c[a] + eps_c[prev_a]) for prev_a in tips):
            continue
        tips.append(a)

    return {
        "h_refl": h_refl, "tips": tips, "tip_basin": tip_basin,
        "prominence": prominence, "tensor_origin": tensor_origin,
        "d_eff_sm": d_eff_sm,
    }


def _test_directional_trend_calibrated(
    D_geo: np.ndarray,
    roots: list[int],
    sinks: list[int],
    lm_vals: np.ndarray,
    cell_cnt: Optional[np.ndarray] = None,
    cell_sum: Optional[np.ndarray] = None,
    cell_sq: Optional[np.ndarray] = None,
    expect_decreasing: bool = True,
    n_comps: int = 1,
    n_splits: int = 1,
) -> bool:
    """
    Calibrated FWER <= 0.05 directional trend test along the unoriented geodesic root-to-sink
    axis s_a = d(a, R) / (d(a, R) + d(a, S)) in [0, 1] across ALL landmarks of the component.

    Replaces the algebraically vacuous `best_sse2 < 0.5 * sse1` check (which was identically
    True for 100% of 2-tip and 3-tip trajectories even on pure noise):
      1. When streamed cell-level moments (cell_cnt, cell_sum, cell_sq) are supplied, computes
         the exact pooled cell-level Welch z-statistic comparing the root half (s < 0.5) vs
         sink half (s >= 0.5) via the law of total variance (Bonferroni one-sided alpha = 0.025/K).
      2. Also requires significant landmark-level monotonic correlation (Spearman p <= 0.05/K)
         in the expected direction across all active landmarks, preventing cell-count inflation
         or 2-tip noise fluctuations from falsely certifying orientation_identifiable=True.
    """
    d_r = np.min(D_geo[roots], axis=0)
    d_s = np.min(D_geo[sinks], axis=0)
    s_lm = d_r / np.maximum(d_r + d_s, 1e-12)
    alpha_k = 0.05 / max(1, int(n_comps) * max(1, int(n_splits)))
    sign_dir = -1.0 if expect_decreasing else 1.0

    if cell_cnt is not None and cell_sum is not None and cell_sq is not None:
        act = (cell_cnt >= 2.0) & np.isfinite(cell_sum) & np.isfinite(cell_sq)
        if int(act.sum()) < 4:
            return False
        n_a = cell_cnt[act]
        mu_a = cell_sum[act] / n_a
        var_a = np.maximum(cell_sq[act] / n_a - mu_a ** 2, 0.0)
        s_a = s_lm[act]
        rm = s_a < 0.5
        sm = s_a >= 0.5
        if int(rm.sum()) < 1 or int(sm.sum()) < 1:
            return False
        n_r, n_s = float(n_a[rm].sum()), float(n_a[sm].sum())
        mu_r = float(np.sum(n_a[rm] * mu_a[rm]) / n_r)
        mu_s = float(np.sum(n_a[sm] * mu_a[sm]) / n_s)
        v_r = float(np.sum(n_a[rm] * (var_a[rm] + (mu_a[rm] - mu_r) ** 2)) / max(n_r - 1.0, 1.0))
        v_s = float(np.sum(n_a[sm] * (var_a[sm] + (mu_a[sm] - mu_s) ** 2)) / max(n_s - 1.0, 1.0))
        se = np.sqrt(v_r / max(n_r, 1.0) + v_s / max(n_s, 1.0) + 1e-30)
        z_welch = ((mu_r - mu_s) if expect_decreasing else (mu_s - mu_r)) / se
        z_crit = float(_sp_norm.ppf(1.0 - 0.5 * alpha_k))
        if z_welch <= z_crit:
            return False
        r_lm, p_lm = _spearmanr(mu_a, sign_dir * s_a)
        if not np.isfinite(r_lm) or not np.isfinite(p_lm):
            return False
        return bool((r_lm > 0.0) and (p_lm <= alpha_k))

    # Fallback when cell-level moments are unavailable (e.g. direct unit-test call): landmark Spearman test
    fin = np.isfinite(lm_vals) & np.isfinite(s_lm)
    if int(fin.sum()) < 4:
        return False
    r_lm, p_lm = _spearmanr(lm_vals[fin], sign_dir * s_lm[fin])
    if not np.isfinite(r_lm) or not np.isfinite(p_lm):
        return False
    return bool((r_lm > 0.0) and (p_lm <= alpha_k))


def partition_tips_by_prior(
    tips: list[int],
    D_geo: np.ndarray,
    P1: np.ndarray,
    has_cycle: bool,
    cycle_core_mask: np.ndarray,
    t_mean_lm: Optional[np.ndarray] = None,
    potency_lm: Optional[np.ndarray] = None,
    omega_ext: Optional[np.ndarray] = None,
    pot_cell_cnt: Optional[np.ndarray] = None,
    pot_cell_sum: Optional[np.ndarray] = None,
    pot_cell_sq: Optional[np.ndarray] = None,
    time_cell_cnt: Optional[np.ndarray] = None,
    time_cell_sum: Optional[np.ndarray] = None,
    time_cell_sq: Optional[np.ndarray] = None,
    n_comps: int = 1,
) -> tuple[list[int], list[int], bool]:
    """Partition tips into unrestricted sources |A| >= 1 and sinks |B| >= 1 with calibrated orientation identifiability."""
    if has_cycle and np.any(cycle_core_mask) and len(tips) >= 1:
        # Cycle core exiting to branch tips: topological orientation is identifiable only when
        # directional flux (time/velocity) or calibrated potency trend confirms exit direction;
        # without directional flux, a cycle-to-branch exit is still structurally directed outward
        # unless a potency prior contradicts it, so report False when purely unoriented.
        core_roots = np.where(cycle_core_mask)[0].tolist()
        ok_cyc = False
        if t_mean_lm is not None:
            ok_cyc = _test_directional_trend_calibrated(
                D_geo, core_roots, tips, P1 @ t_mean_lm,
                time_cell_cnt, time_cell_sum, time_cell_sq, expect_decreasing=False, n_comps=n_comps,
            )
        elif omega_ext is not None and np.max(np.abs(omega_ext)) > 1e-6:
            div_all = P1 @ omega_ext.sum(axis=1)
            ok_cyc = _test_directional_trend_calibrated(
                D_geo, core_roots, tips, div_all, expect_decreasing=True, n_comps=n_comps,
            )
        if not ok_cyc and potency_lm is not None:
            ok_cyc = _test_directional_trend_calibrated(
                D_geo, core_roots, tips, P1 @ potency_lm,
                pot_cell_cnt, pot_cell_sum, pot_cell_sq, expect_decreasing=True, n_comps=n_comps,
            )
        return core_roots, tips, ok_cyc
    if len(tips) == 0:
        return [0], [len(D_geo) - 1], False
    if len(tips) == 1:
        # Promote single-tip arc to its two antipodal geodesic endpoints so directional priors
        # (time, potency, velocity) orient and test it through the exact same calibrated path.
        tips = [tips[0], int(np.argmax(D_geo[tips[0]]))]

    def _split_1d(vals: np.ndarray) -> tuple[list[int], list[int]]:
        order = np.argsort(vals)
        sv = vals[order]
        best_sse2, best_k = np.inf, 1
        for k in range(1, len(sv)):
            s2 = float(np.sum((sv[:k] - sv[:k].mean()) ** 2) + np.sum((sv[k:] - sv[k:].mean()) ** 2))
            if s2 < best_sse2:
                best_sse2, best_k = s2, k
        return [tips[i] for i in order[:best_k]], [tips[i] for i in order[best_k:]]

    if t_mean_lm is not None:
        t_sm = P1 @ t_mean_lm
        rts, snk = _split_1d(t_sm[tips])
        ok_t = _test_directional_trend_calibrated(
            D_geo, rts, snk, t_sm,
            time_cell_cnt, time_cell_sum, time_cell_sq, expect_decreasing=False,
            n_comps=n_comps, n_splits=max(2, 2 * (len(tips) - 1)),
        )
        return rts, snk, ok_t
    if omega_ext is not None and np.max(np.abs(omega_ext)) > 1e-6:
        div_all = P1 @ omega_ext.sum(axis=1)
        div = div_all[tips]
        rts = [tips[i] for i in range(len(tips)) if div[i] > 0]
        snk = [tips[i] for i in range(len(tips)) if div[i] <= 0]
        if rts and snk:
            ok_v = _test_directional_trend_calibrated(
                D_geo, rts, snk, div_all, expect_decreasing=True, n_comps=n_comps,
            )
            return rts, snk, ok_v
    if potency_lm is not None:
        pot_sm = P1 @ potency_lm
        snk, rts = _split_1d(pot_sm[tips])
        # Monotone-invariant physical root condition: a tip strictly below the global manifold
        # median potency cannot be a pluripotent source whenever another tip sits above the median.
        med_all = float(np.median(pot_sm))
        hi_rts = [t for t in rts if pot_sm[t] >= med_all]
        if hi_rts and len(hi_rts) < len(rts):
            lo_rts = [t for t in rts if pot_sm[t] < med_all]
            rts = hi_rts
            snk = snk + lo_rts
        ok_p = _test_directional_trend_calibrated(
            D_geo, rts, snk, pot_sm, pot_cell_cnt, pot_cell_sum, pot_cell_sq,
            expect_decreasing=True, n_comps=n_comps, n_splits=max(2, 2 * (len(tips) - 1)),
        )
        return rts, snk, ok_p
    return [tips[0]], tips[1:], False


def _solve_singleton_committors(P_mat: np.ndarray, sinks: list[int]) -> np.ndarray:
    """Solve raw forward hitting probabilities q_k^+ to singleton Dirichlet tips S_k = {s_k}."""
    Mc = P_mat.shape[0]
    K = len(sinks)
    q = np.zeros((Mc, max(K, 1)), dtype=np.float64)
    if K <= 1:
        q[:, 0] = 1.0
        return q
    Q_mat = P_mat - np.eye(Mc)
    sink_mask = np.zeros(Mc, dtype=bool)
    sink_mask[sinks] = True
    free = np.where(~sink_mask)[0]
    if len(free) == 0:
        for k, s_k in enumerate(sinks):
            q[s_k, k] = 1.0
    else:
        Q_ff = sp.csc_matrix(-Q_mat[np.ix_(free, free)] + 1e-12 * np.eye(len(free)))
        lu_ff = splu(Q_ff)
        for k, s_k in enumerate(sinks):
            q[s_k, k] = 1.0
            rhs = Q_mat[free, s_k]
            q[free, k] = np.clip(lu_ff.solve(rhs), 0.0, 1.0)
    rs = q.sum(axis=1, keepdims=True)
    return np.divide(q, rs, out=np.full_like(q, 1.0 / K), where=rs > 1e-12)


def solve_tpt_and_pseudotime(
    P: np.ndarray,
    pi: np.ndarray,
    D_geo: np.ndarray,
    edge_mask: np.ndarray,
    edge_len: np.ndarray,
    roots: list[int],
    sinks: list[int],
    Zc: np.ndarray,
    t_mean_lm: Optional[np.ndarray] = None,
    D_cost_geo: Optional[np.ndarray] = None,
    op_local: Optional[dict] = None,
    branch_offset: int = 0,
    Pi_list: Optional[list[np.ndarray]] = None,
    rhos_c: Optional[np.ndarray] = None,
) -> dict:
    """
    Exact Transition Path Theory (TPT) forward committors, reactive current J_eff, and
    Crane heat-method continuous Hodge-integrated arc-length pseudotime:
      - Snapshot mode: singleton Dirichlet tips + exact Doob h-transform (Bayesian uniform-prior
        posterior q_k^+ / q_k^+(R)), eliminating hierarchical Gromov-core inversions and arm clamping.
      - Time-course mode (when Pi_list and rhos_c are provided): exact time-inhomogeneous finite-time
        TPT (backward/forward Chapman-Kolmogorov recursion on {Pi_k} with Coifman-Lafon equilibrium
        terminal closure), avoiding sink-trapped stationary distribution collapse at large T.
      - Pseudotime: continuous unit-tangent gradient projection <(X_u + X_v)/2, z_v - z_u>
        (Crane et al., 2013), replacing discontinuous np.sign targets and tanh weights (falling
        back to np.sign(d_from_root) only on edges whose midpoint tangent norm is <= 1e-12).
    """
    Mc = P.shape[0]
    K = len(sinks)
    root_mask = np.zeros(Mc, dtype=bool)
    root_mask[roots] = True
    sink_tip_mask = np.zeros(Mc, dtype=bool)
    sink_tip_mask[sinks] = True
    bnd = root_mask | sink_tip_mask
    interior = np.where(~bnd)[0]

    use_finite_time = (
        Pi_list is not None
        and len(Pi_list) >= 1
        and rhos_c is not None
        and len(rhos_c) == len(Pi_list) + 1
    )

    if use_finite_time:
        P_eq = op_local["P"] if (op_local is not None and "P" in op_local) else P
        Q_eq = P_eq - np.eye(Mc)
        q_eq = _solve_singleton_committors(P_eq, sinks)
        q_eq_tot = np.zeros(Mc, dtype=np.float64)
        q_eq_tot[sink_tip_mask] = 1.0
        if len(interior) > 0:
            Q_ii = sp.csr_matrix(-Q_eq[np.ix_(interior, interior)] + 1e-12 * np.eye(len(interior)))
            rhs_tot = Q_eq[np.ix_(interior, np.where(sink_tip_mask)[0])].sum(axis=1)
            q_eq_tot[interior] = np.clip(spsolve(Q_ii, rhs_tot), 0.0, 1.0)

        T_c = len(rhos_c)
        P_steps: list[np.ndarray] = []
        B_steps: list[np.ndarray] = []
        for Pi_k in Pi_list:
            m_out = Pi_k.sum(axis=1, keepdims=True)
            m_in = Pi_k.sum(axis=0, keepdims=True).T
            P_k = np.divide(Pi_k, m_out, out=np.eye(Mc, dtype=np.float64), where=m_out > 1e-30)
            B_k = np.divide(Pi_k.T, m_in, out=np.eye(Mc, dtype=np.float64), where=m_in > 1e-30)
            P_steps.append(P_k)
            B_steps.append(B_k)

        q_plus_seq = [None] * T_c
        q_plus_seq[T_c - 1] = q_eq.copy()
        q_pt_seq = [None] * T_c
        q_pt_seq[T_c - 1] = q_eq_tot.copy()
        for k in range(T_c - 2, -1, -1):
            q_k = P_steps[k] @ q_plus_seq[k + 1]
            if K >= 2:
                for c_idx, s_c in enumerate(sinks):
                    q_k[s_c, :] = 0.0
                    q_k[s_c, c_idx] = 1.0
            q_plus_seq[k] = q_k

            qt_k = P_steps[k] @ q_pt_seq[k + 1]
            qt_k[sink_tip_mask] = 1.0
            qt_k[root_mask] = 0.0
            q_pt_seq[k] = qt_k

        q_minus_seq = [None] * T_c
        q_m0 = np.clip(1.0 - q_eq_tot, 0.0, 1.0)
        q_m0[root_mask] = 1.0
        q_m0[sink_tip_mask] = 0.0
        q_minus_seq[0] = q_m0
        for k in range(T_c - 1):
            qm_next = B_steps[k] @ q_minus_seq[k]
            qm_next[root_mask] = 1.0
            qm_next[sink_tip_mask] = 0.0
            q_minus_seq[k + 1] = qm_next

        # Exact time-integrated reactive current (zero division by vanishing stationary pi)
        J_raw = np.zeros((Mc, Mc), dtype=np.float64)
        for k, Pi_k in enumerate(Pi_list):
            J_raw += q_minus_seq[k][:, None] * Pi_k * q_pt_seq[k + 1][None, :]
        J_net = J_raw - J_raw.T
        J_eff = np.maximum(J_net, 0.0)

        # Occupancy-marginalized forward fate committors across observed slices
        occ = np.sum(rhos_c, axis=0)
        fate_num = np.zeros((Mc, max(K, 1)), dtype=np.float64)
        for k in range(T_c):
            fate_num += rhos_c[k][:, None] * q_plus_seq[k]
        fate_probs = np.divide(fate_num, occ[:, None], out=q_eq.copy(), where=occ[:, None] > 1e-12)
        if K >= 2:
            for c_idx, s_c in enumerate(sinks):
                fate_probs[s_c, :] = 0.0
                fate_probs[s_c, c_idx] = 1.0
            rs = fate_probs.sum(axis=1, keepdims=True)
            fate_probs = np.divide(fate_probs, rs, out=np.full_like(fate_probs, 1.0 / K), where=rs > 1e-12)
        else:
            fate_probs[:, 0] = 1.0
    else:
        fate_probs = _solve_singleton_committors(P, sinks)
        if K >= 2 and t_mean_lm is None:
            # Exact Doob h-transform / Bayesian uniform-prior calibration removes harmonic arm-length bias
            root_free = [r for r in roots if not sink_tip_mask[r]]
            if not root_free:
                root_free = list(roots)
            q_root = np.mean(fate_probs[root_free], axis=0)
            scale = np.where(q_root > 1e-12, 1.0 / np.maximum(q_root, 1e-12), 1.0)
            fate_probs = fate_probs * scale[None, :]
            rs = fate_probs.sum(axis=1, keepdims=True)
            fate_probs = np.divide(fate_probs, rs, out=np.full_like(fate_probs, 1.0 / K), where=rs > 1e-12)

        # Exact NESS reactive current J_eff
        Q = P - np.eye(Mc)
        q_plus_tot = np.zeros(Mc, dtype=np.float64)
        q_plus_tot[sink_tip_mask] = 1.0
        q_minus = np.zeros(Mc, dtype=np.float64)
        q_minus[root_mask] = 1.0
        if len(interior) > 0:
            Q_ii = sp.csr_matrix(-Q[np.ix_(interior, interior)] + 1e-12 * np.eye(len(interior)))
            q_plus_tot[interior] = np.clip(spsolve(Q_ii, Q[np.ix_(interior, np.where(sink_tip_mask)[0])].sum(axis=1)), 0.0, 1.0)
            Q_rev = (pi[:, None] * Q).T / np.maximum(pi[:, None], 1e-30)
            np.fill_diagonal(Q_rev, 0.0)
            np.fill_diagonal(Q_rev, -Q_rev.sum(axis=1))
            Qr_ii = sp.csr_matrix(-Q_rev[np.ix_(interior, interior)] + 1e-12 * np.eye(len(interior)))
            q_minus[interior] = np.clip(spsolve(Qr_ii, Q_rev[np.ix_(interior, np.where(root_mask)[0])].sum(axis=1)), 0.0, 1.0)
        J_raw = pi[:, None] * q_minus[:, None] * P * q_plus_tot[None, :]
        J_net = J_raw - J_raw.T
        J_eff = np.maximum(J_net, 0.0)

    fp_safe = np.clip(fate_probs, 1e-12, 1.0)
    fate_entropy = -np.sum(fp_safe * np.log(fp_safe), axis=1)

    # Crane heat-method continuous Hodge-integrated arc-length pseudotime:
    # d_0^* W d_0 Phi = d_0^* W omega, with omega_uv = <(X_u + X_v)/2, z_v - z_u>
    d_from_root = np.min(D_geo[roots], axis=0)
    u_idx, v_idx = np.where(np.triu(edge_mask, k=1))
    if len(u_idx) == 0:
        phi = d_from_root.copy()
    else:
        ell = edge_len[u_idx, v_idx]
        w_e = 1.0 / np.maximum(ell ** 2, 1e-12)
        P_grad = op_local["P"] if (op_local is not None and "P" in op_local) else P

        def _unit_rows(V: np.ndarray) -> np.ndarray:
            nrm = np.linalg.norm(V, axis=1, keepdims=True)
            return np.divide(V, nrm, out=np.zeros_like(V), where=nrm > 1e-12)

        if t_mean_lm is not None:
            # Resolvent-smoothed time gradient (I + L / mu_1)^{-1} t_mean_lm + WFR reactive flux direction
            if op_local is not None and "psi" in op_local and "mu" in op_local and len(op_local["mu"]) >= 2:
                psi_l = op_local["psi"]
                mu_l = np.asarray(op_local["mu"], dtype=np.float64)
                pi_l = np.asarray(op_local["pi"], dtype=np.float64)
                mu1_l = max(float(mu_l[1]), 1e-12)
                coeffs_t = (psi_l.T * pi_l[None, :]) @ t_mean_lm
                t_smooth = psi_l @ (coeffs_t / (1.0 + mu_l / mu1_l))
            else:
                t_smooth = t_mean_lm
            W_t = P_grad * (t_smooth[None, :] - t_smooth[:, None])
            X_t = (W_t @ Zc) - (W_t.sum(axis=1, keepdims=True) * Zc)
            X_j = (J_net @ Zc) - (J_net.sum(axis=1, keepdims=True) * Zc)
            X_a = _unit_rows(X_t) + _unit_rows(X_j)
        else:
            W_d = P_grad * (d_from_root[None, :] - d_from_root[:, None])
            X_a = (W_d @ Zc) - (W_d.sum(axis=1, keepdims=True) * Zc)

        X_hat = _unit_rows(X_a)
        x_mid = 0.5 * (X_hat[u_idx] + X_hat[v_idx])
        dz_e = Zc[v_idx] - Zc[u_idx]
        target = np.sum(x_mid * dz_e, axis=1)
        zero_mid = np.linalg.norm(x_mid, axis=1) <= 1e-12
        if np.any(zero_mid):
            target[zero_mid] = np.sign(d_from_root[v_idx[zero_mid]] - d_from_root[u_idx[zero_mid]]) * ell[zero_mid]

        n_e = len(u_idx)
        rows = np.concatenate([np.arange(n_e), np.arange(n_e)])
        cols = np.concatenate([u_idx, v_idx])
        vals = np.concatenate([-np.ones(n_e), np.ones(n_e)])
        B_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n_e, Mc))
        W_sp = sp.diags(w_e)
        L_hodge = (B_sp.T @ W_sp @ B_sp).tolil()
        rhs_h = B_sp.T @ (w_e * target)
        pin = int(roots[0])
        L_hodge[pin, :] = 0.0
        L_hodge[pin, pin] = 1.0
        rhs_h[pin] = 0.0
        phi = spsolve(L_hodge.tocsr() + 1e-10 * sp.eye(Mc, format="csr"), rhs_h)
        phi -= float(np.min(phi))

    # Forward drift velocity field
    dphi = phi[None, :] - phi[:, None]
    fwd_w = np.where(edge_mask & (dphi > 0), P * dphi, 0.0)
    if t_mean_lm is not None:
        fwd_w = fwd_w + np.maximum(J_eff, 0.0) / (float(np.max(J_eff)) + 1e-30) * np.where(edge_mask, 1.0, 0.0)
    row_s = fwd_w.sum(axis=1, keepdims=True)
    P_dir = np.divide(fwd_w, row_s, out=np.eye(Mc), where=row_s > 1e-15)
    v_lm = (P_dir @ Zc) - Zc

    # Branch labels
    branch_lm = np.zeros(Mc, dtype=int)
    if K >= 2:
        top_k = np.argmax(fate_probs, axis=1)
        top_p = np.max(fate_probs, axis=1)
        commit_thr = 0.5 * (1.0 + 1.0 / K)
        branch_lm = np.where(top_p >= commit_thr, branch_offset + top_k + 1, 0)

    return {
        "fate_probs": fate_probs, "fate_entropy": fate_entropy,
        "pseudotime": phi, "velocity_lm": v_lm, "P_dir_lm": P_dir,
        "J_eff": J_eff, "J_net": J_net, "branch_lm": branch_lm,
    }


def compute_cyclic_velocity(
    Zc: np.ndarray,
    theta: np.ndarray,
    edge_mask: np.ndarray,
    edge_len: np.ndarray,
    eps_bar: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute intrinsic forward tangential velocity along circular coordinate theta."""
    Mc = Zc.shape[0]
    dth = (theta[None, :] - theta[:, None] + np.pi) % (2.0 * np.pi) - np.pi
    w = np.where(edge_mask & (dth > 0), np.exp(-(edge_len ** 2) / (4.0 * max(eps_bar, 1e-12))) * dth, 0.0)
    rs = w.sum(axis=1, keepdims=True)
    P_cyc = np.divide(w, rs, out=np.eye(Mc), where=rs > 1e-15)
    return (P_cyc @ Zc) - Zc, P_cyc
