"""
Neumann Heat-Kernel Reflection & 0-D Morse Persistence Tip Discovery,
Multi-Scale Dyadic Coifman-Lafon Diffusion-Tensor Unrooted Origin,
Screened Feynman-Kac Robin & Finite-Time TPT Committors,
and Fermat-2 Crane Hodge Arc-Length Pseudotime for Rheon v0.7.0.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigvalsh as _eigvalsh
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import spsolve, splu, eigsh as _eigsh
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


def _cov_effective_rank(Pt: np.ndarray, Z0: np.ndarray, ZZ_flat: Optional[np.ndarray]) -> np.ndarray:
    """Von Neumann effective rank exp(H_vN(Cov_{Pt}(Z0))) for every row of Pt."""
    Mc, r = Z0.shape
    mu_t = Pt @ Z0
    out = np.ones(Mc, dtype=np.float64)
    if ZZ_flat is not None:
        cov = (Pt @ ZZ_flat).reshape(Mc, r, r) - mu_t[:, :, None] * mu_t[:, None, :]
        cov = 0.5 * (cov + cov.swapaxes(-1, -2))
        ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        s = ev.sum(axis=1)
        ok = s > 1e-12
        p = ev[ok] / s[ok, None]
        out[ok] = np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1))
        return out
    for a in range(Mc):
        cov_a = (Z0.T * Pt[a]) @ Z0 - np.outer(mu_t[a], mu_t[a])
        ev_a = np.maximum(np.linalg.eigvalsh(0.5 * (cov_a + cov_a.T)), 0.0)
        s_a = float(ev_a.sum())
        if s_a > 1e-12:
            p_a = ev_a / s_a
            out[a] = np.exp(-float(np.sum(p_a * np.log(np.maximum(p_a, 1e-12)))))
    return out


def diffusion_tensor_origin(
    P1: np.ndarray,
    Z_c: np.ndarray,
    evals: Optional[np.ndarray] = None,
) -> tuple[int, np.ndarray]:
    """
    Multi-scale dyadic Coifman-Lafon diffusion metric tensor rank:
      Gamma_t(a) = sum_b (P1^t)_{ab} (z_b - mu_{t,a})(z_b - mu_{t,a})^T,
      d_eff(a) = (1 / (s_max + 1)) * sum_{s=0}^{s_max} exp(H_vN(Gamma_{2^s}(a))),
    integrated from 1 step up to the canonical 2nd-mode relaxation horizon 1 / (1 - lam_2)
    (matching the heat-kernel tip-isolation scale) and smoothed by P1 @ (P1 @ d_eff).
    Averaging across dyadic diffusion scales rejects microscopic noise-tube fluctuations
    while isolating multipotent branch hubs and high-dimensional progenitor states.
    """
    Mc = P1.shape[0]
    r = Z_c.shape[1]
    if Mc <= 1 or r <= 1:
        return 0, np.ones(Mc, dtype=np.float64)
    Z0 = Z_c - Z_c.mean(axis=0, keepdims=True)
    ZZ_flat = (Z0[:, :, None] * Z0[:, None, :]).reshape(Mc, r * r) if r * r <= 1024 else None
    s_max = 0
    if evals is not None and len(evals) >= 2:
        lam2 = float(evals[min(2, len(evals) - 1)])
        s_max = min(10, max(1, int(np.ceil(np.log2(max(1.0 / max(1.0 - lam2, 1e-4), 2.0))))))
    d_sum = np.zeros(Mc, dtype=np.float64)
    Ps = P1
    for s in range(s_max + 1):
        d_sum += _cov_effective_rank(Ps, Z0, ZZ_flat)
        if s < s_max:
            Ps = Ps @ Ps
    d_eff_sm = P1 @ (P1 @ (d_sum / float(s_max + 1)))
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
    1. Continuous-rank integrated band-pass Neumann heat-kernel return diagonal over
       [1/mu_{k_eff}, 1/mu_1] (1-step smoothed) with exact 0-D Morse superlevel persistence.
    2. Multi-scale dyadic Coifman-Lafon diffusion-tensor rank unrooted origin discovery.
    """
    P1 = op_one["P"]
    Mc = P1.shape[0]
    psi = op_one["psi"]
    mu = op_one["mu"]

    # Multi-scale integrated Neumann heat-kernel return diagonal over [1/mu_{k_eff}, 1/mu_1],
    # where k_eff = exp(H_vN(Cov(Z_c))) is the von Neumann effective rank (log-interpolated, >= 2).
    mu_pos = np.maximum(mu[1:], 1e-12)
    if len(mu_pos) == 0:
        h_refl = np.ones(Mc, dtype=np.float64)
    else:
        Zc0 = Z_c - np.mean(Z_c, axis=0, keepdims=True)
        sv2 = np.linalg.svd(Zc0, compute_uv=False) ** 2
        s_tot = float(sv2.sum())
        p_sv = sv2 / max(s_tot, 1e-30)
        k_eff = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12))))) if s_tot > 1e-30 else 2.0
        k_pos = float(np.clip(k_eff - 1.0, min(1.0, float(len(mu_pos) - 1)), float(len(mu_pos) - 1)))
        mu_hi = float(np.exp(np.interp(k_pos, np.arange(len(mu_pos), dtype=np.float64), np.log(mu_pos))))
        t_lo = 1.0 / mu_hi
        t_hi = 1.0 / float(mu_pos[0])
        x = -mu_pos * max(t_hi - t_lo, 0.0)
        x_safe = np.where(np.abs(x) > 1e-12, x, 1.0)
        phi1 = np.where(np.abs(x) > 1e-12, np.expm1(x_safe) / x_safe, 1.0 + 0.5 * x)
        g_weights = np.exp(-mu_pos * t_lo) * phi1
        h_raw = (psi[:, 1:] ** 2) @ g_weights
        h_refl = P1 @ h_raw

    tensor_origin, d_eff_sm = diffusion_tensor_origin(P1, Z_c, evals=op_one.get("evals"))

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
        "d_eff_sm": d_eff_sm, "tip_adj": adj,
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
    phi_vel: Optional[np.ndarray] = None,
    edge_mask: Optional[np.ndarray] = None,
    eps_c: Optional[np.ndarray] = None,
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
            field_v = phi_vel if phi_vel is not None else (P1 * omega_ext).sum(axis=1)
            ok_cyc = _test_directional_trend_calibrated(
                D_geo, core_roots, tips, field_v, expect_decreasing=(phi_vel is None), n_comps=n_comps,
            )
        if not ok_cyc and potency_lm is not None:
            ok_cyc = _test_directional_trend_calibrated(
                D_geo, core_roots, tips, P1 @ potency_lm,
                pot_cell_cnt, pot_cell_sum, pot_cell_sq, expect_decreasing=True, n_comps=n_comps,
            )
        return core_roots, tips, ok_cyc
    has_vel_pot = (
        omega_ext is not None and phi_vel is not None and t_mean_lm is None
        and float(np.max(np.abs(omega_ext))) > 1e-6 and float(np.ptp(phi_vel)) > 1e-12
    )
    if len(tips) == 0 and not has_vel_pot:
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
        if phi_vel is not None:
            # Morse-Smale sources (maxima of -phi_vel) and sinks (maxima of +phi_vel) of gradient potential
            Mc = len(D_geo)
            adj_v = (edge_mask if edge_mask is not None else (P1 >= (1.0 / max(Mc, 2)))) & (~np.eye(Mc, dtype=bool))
            span_v = float(np.max(phi_vel) - np.min(phi_vel)) + 1e-12

            def _ms_peaks(f_v: np.ndarray) -> list[int]:
                cp, pr, _ = morse_superlevel_peaks(f_v, adj_v, rel_prom_min=0.25)
                kept = []
                for a in cp:
                    min_d = (lambda b: 3.0 * np.sqrt(eps_c[a] + eps_c[b])) if eps_c is not None else (lambda b: 0.0)
                    if pr[a] >= 0.05 * span_v and all(D_geo[a, b] >= min_d(b) for b in kept):
                        kept.append(a)
                return kept if kept else [int(np.argmax(f_v))]

            rts = _ms_peaks(-phi_vel)
            snk = [s for s in _ms_peaks(phi_vel) if s not in rts] or [int(np.argmax(phi_vel))]
            field_v, exp_dec = phi_vel, False
        else:
            field_v = (P1 * omega_ext).sum(axis=1)
            rts = [t for t in tips if field_v[t] > 0.0]
            snk = [t for t in tips if field_v[t] <= 0.0]
            exp_dec = True
        if rts and snk and rts != snk:
            ok_v = _test_directional_trend_calibrated(
                D_geo, rts, snk, field_v, expect_decreasing=exp_dec,
                n_comps=n_comps, n_splits=max(2, len(rts) + len(snk)),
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


def _fundamental_spectral_gap(
    P_mat: np.ndarray,
    pi: Optional[np.ndarray] = None,
    op_local: Optional[dict] = None,
) -> float:
    """Return the smallest nonzero relaxation rate 1 - lambda_1 of the reversible Markov operator."""
    if op_local is not None and "evals" in op_local and len(op_local["evals"]) > 1:
        return max(float(1.0 - op_local["evals"][1]), 0.0)
    Mc = P_mat.shape[0]
    if Mc <= 1:
        return 0.0
    w_pi = np.asarray(pi, dtype=np.float64) if pi is not None else np.full(Mc, 1.0 / Mc)
    sp_i = np.sqrt(np.maximum(w_pi, 1e-30))
    S = (sp_i[:, None] * P_mat) / sp_i[None, :]
    S = 0.5 * (S + S.T)
    if Mc > 256:
        try:
            ev = _eigsh(sp.csr_matrix(S), k=2, which="LA", v0=np.ones(Mc) / np.sqrt(float(Mc)), return_eigenvectors=False)
        except Exception:
            ev = _eigvalsh(S)
    else:
        ev = _eigvalsh(S)
    return max(float(1.0 - np.sort(ev)[-2]), 0.0)


def _solve_singleton_committors(
    P_mat: np.ndarray,
    sinks: list[int],
    edge_mask: Optional[np.ndarray] = None,
    pi: Optional[np.ndarray] = None,
    op_local: Optional[dict] = None,
) -> np.ndarray:
    """
    Solve laziness-invariant spectrally-screened Feynman-Kac Robin committors:
      (gamma * I - Q + diag(sum_m kappa_m)) q_k = kappa_k,
    where gamma = 1 - lambda_1 is the fundamental spectral gap and kappa_k(j) = (1 - P_jj) * w_k(j)
    distributes soft absorption smoothly over the local tangent neighborhood of each tip s_k,
    eliminating Wiener-capacity transience collapse in d >= 3 without hard clamping.
    """
    Mc = P_mat.shape[0]
    K = len(sinks)
    q = np.zeros((Mc, max(K, 1)), dtype=np.float64)
    if K <= 1:
        q[:, 0] = 1.0
        return q
    gamma = _fundamental_spectral_gap(P_mat, pi=pi, op_local=op_local)
    P_ref = op_local["P"] if (op_local is not None and "P" in op_local) else P_mat
    exit_r = np.maximum(1.0 - np.diag(P_mat), 1e-12)
    kappa = np.zeros((Mc, K), dtype=np.float64)
    for k, s_k in enumerate(sinks):
        vec = P_ref[s_k, :].copy()
        vec[s_k] = 0.0
        if edge_mask is not None:
            vec *= edge_mask[s_k]
        vmax = float(vec.max())
        w_k = (vec / vmax) if vmax > 1e-30 else np.zeros(Mc, dtype=np.float64)
        w_k[s_k] = 1.0
        kappa[:, k] = exit_r * w_k
        kappa[s_k, k] = max(float(kappa[s_k, k]), gamma, 1e-12)
    diag_add = gamma + kappa.sum(axis=1) + 1e-12
    A_sp = sp.csc_matrix(-P_mat + np.diag(1.0 + diag_add))
    lu_a = splu(A_sp)
    for k in range(K):
        q[:, k] = np.clip(lu_a.solve(kappa[:, k]), 0.0, None)
    rs = q.sum(axis=1, keepdims=True)
    return np.divide(q, rs, out=np.full_like(q, 1.0 / K), where=rs > 1e-30)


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
    phi_vel: Optional[np.ndarray] = None,
) -> dict:
    """
    Exact Transition Path Theory (TPT) forward committors, reactive current J_eff, and
    Crane heat-method continuous Hodge-integrated arc-length pseudotime:
      - Snapshot mode: spectrally-screened (killed-walk) Feynman-Kac Robin committors at
        gamma = 1 - lambda_1 + exact Doob h-transform (q_k^+ / q_k^+(R)), avoiding both
        high-dimensional singleton transience collapse and hard arm clamping.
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
        q_eq = _solve_singleton_committors(P_eq, sinks, edge_mask=edge_mask, pi=pi, op_local=op_local)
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
        fate_probs = _solve_singleton_committors(P, sinks, edge_mask=edge_mask, pi=pi, op_local=op_local)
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
        elif phi_vel is not None:
            W_d = P_grad * (phi_vel[None, :] - phi_vel[:, None])
            X_a = (W_d @ Zc) - (W_d.sum(axis=1, keepdims=True) * Zc)
        else:
            # Multi-scale biharmonic diffusion potential (Lipman, Rustamov & Funkhouser 2010) on the Coifman-Lafon operator:
            # integrates across all paths at all diffusion scales instead of a single landmark
            # Fermat-2 shortest path, eliminating shortcut instability before Crane-Hodge integration.
            el_sc = max(float(np.median(ell)), 1e-12)
            el2_n = (edge_len / el_sc) ** 2
            if op_local is not None and "psi" in op_local and "mu" in op_local and len(op_local["mu"]) >= 2:
                psi_l = op_local["psi"][:, 1:]
                mu_l = np.asarray(op_local["mu"][1:], dtype=np.float64)
                crd = psi_l / np.maximum(mu_l, 1e-9)[None, :]
                u_pot = np.min(np.linalg.norm(crd[:, None, :] - crd[roots][None, :, :], axis=2), axis=1)
            else:
                u_pot = d_from_root.copy()
            has_op_scale = (
                op_local is not None
                and len(op_local.get("mu", ())) >= 2
                and len(op_local.get("evals", ())) >= 2
                and float(op_local["mu"][1]) > 1e-12
            )
            eb = (1.0 - float(op_local["evals"][1])) / float(op_local["mu"][1]) if has_op_scale else (el_sc ** 2)
            eb_n = max(eb / (el_sc ** 2), 1e-12)
            has_nb = np.any(edge_mask, axis=1, keepdims=True)
            el2_min = np.where(has_nb, np.min(np.where(edge_mask, el2_n, np.inf), axis=1, keepdims=True), 0.0)
            valid_e = edge_mask & np.isfinite(u_pot[None, :]) & np.isfinite(u_pot[:, None])
            arg = np.where(valid_e, -(el2_n - el2_min) / (4.0 * eb_n), -np.inf)
            w_grad = np.where(valid_e, np.exp(arg) / np.maximum(el2_n, 1e-12), 0.0)
            u_fin = np.where(np.isfinite(u_pot), u_pot, 0.0)
            W_d = np.where(valid_e, w_grad * (u_fin[None, :] - u_fin[:, None]), 0.0)
            X_a = (W_d @ Zc) - (W_d.sum(axis=1, keepdims=True) * Zc)

        X_hat = _unit_rows(X_a)
        x_mid = 0.5 * (X_hat[u_idx] + X_hat[v_idx])
        dz_e = Zc[v_idx] - Zc[u_idx]
        target = np.sum(x_mid * dz_e, axis=1)
        zero_mid = np.linalg.norm(x_mid, axis=1) <= 1e-12
        if np.any(zero_mid):
            fb = phi_vel if (t_mean_lm is None and phi_vel is not None) else d_from_root
            target[zero_mid] = np.sign(fb[v_idx[zero_mid]] - fb[u_idx[zero_mid]]) * ell[zero_mid]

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
